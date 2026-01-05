import os
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
from utils.utils import build_sim, build_knn_normalized_graph
class SpectralDenoisingModule(nn.Module):
    def __init__(self, embedding_dim):
        super(SpectralDenoisingModule, self).__init__()

        freq_domain_len = embedding_dim // 2 + 1
    
        self.image_filter = self._create_filter(freq_domain_len)
        self.text_filter = self._create_filter(freq_domain_len)
        self.fusion_filter = self._create_filter(freq_domain_len)

    def _create_filter(self, freq_domain_len):
        
        return nn.Sequential(
            nn.Linear(freq_domain_len, freq_domain_len),
            nn.Sigmoid()
        )
    def forward(self, image_embeds, text_embeds):
        image_fft = torch.fft.rfft(image_embeds, dim=1, norm='ortho')
        text_fft = torch.fft.rfft(text_embeds, dim=1, norm='ortho')
        image_gate = self.image_filter(image_fft.abs()) 
        text_gate = self.text_filter(text_fft.abs())
        image_fft_denoised = image_fft * image_gate
        text_fft_denoised = text_fft * text_gate
     
        image_conv = torch.fft.irfft(image_fft_denoised, n=image_embeds.shape[1], dim=1, norm='ortho')
        text_conv = torch.fft.irfft(text_fft_denoised, n=text_embeds.shape[1], dim=1, norm='ortho')
    
        fusion_fft = text_fft * image_fft
        fusion_gate = self.fusion_filter(fusion_fft.abs())
        fusion_fft_denoised = fusion_fft * fusion_gate
        fusion_conv = torch.fft.irfft(fusion_fft_denoised, n=image_embeds.shape[1], dim=1, norm='ortho')
        return image_conv, text_conv, fusion_conv


class SMG_Rec(GeneralRecommender):
    def __init__(self, config, dataset):
        super(SMG_Rec, self).__init__(config, dataset)
        self.sparse = True
        self.cl_loss = config['cl_loss']
        self.n_ui_layers = config['n_ui_layers']
        self.embedding_dim = config['embedding_size']
        self.knn_k = config['knn_k']
        self.n_layers = config['n_layers']
        self.reg_weight = config['reg_weight']
        self.dropout_rate = config['dropout_rate']
        self.dropout = nn.Dropout(self.dropout_rate)
        self.social_reg = config['social_reg']
        self.uu_k = config['uu_k']
        self.mm_image_weight = config['mm_image_weight']
        self.keep_edge_ratio = config['keep_edge_ratio']
        self.n_uu_layers = config['n_uu_layers']
        self.n_nodes = self.n_users + self.n_items

        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form='coo').astype(np.float32)
        self.edge_indices, self.edge_values = self.get_edge_info()
        self.edge_indices, self.edge_values = self.edge_indices.to(self.device), self.edge_values.to(self.device)
        self.edge_full_indices = torch.arange(self.edge_values.size(0)).to(self.device)
        
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
        image_adj_file = os.path.join(dataset_path, 'image_adj_{}_{}.pt'.format(self.knn_k, self.sparse))
        text_adj_file = os.path.join(dataset_path, 'text_adj_{}_{}.pt'.format(self.knn_k, self.sparse))
        mm_adj_file = os.path.join(dataset_path, 'mm_adj_{}_{}.pt'.format(self.knn_k, self.sparse))
        
        self.norm_adj = self.get_norm_adj_mat().to(self.device)
        self.R = self.sparse_mx_to_torch_sparse_tensor(self.R).float().to(self.device)
        #self.norm_adj = self.sparse_mx_to_torch_sparse_tensor(self.norm_adj).float().to(self.device)
        self.social_adj = None
        self.social_adj_created = False
        self.spectral_denoiser = SpectralDenoisingModule(self.embedding_dim)

        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(self.v_feat, freeze=False)
            if os.path.exists(image_adj_file):
                image_adj = torch.load(image_adj_file)
            else:
                image_adj = build_sim(self.image_embedding.weight.detach())
                image_adj = build_knn_normalized_graph(image_adj, topk=self.knn_k, is_sparse=self.sparse,
                                                       norm_type='sym')
                torch.save(image_adj, image_adj_file)
            self.image_original_adj = image_adj.cuda()

        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(self.t_feat, freeze=False)
            if os.path.exists(text_adj_file):
                text_adj = torch.load(text_adj_file)
            else:
                text_adj = build_sim(self.text_embedding.weight.detach())
                text_adj = build_knn_normalized_graph(text_adj, topk=self.knn_k, is_sparse=self.sparse, norm_type='sym')
                torch.save(text_adj, text_adj_file)
            self.text_original_adj = text_adj.cuda()
        
        if self.image_original_adj is not None and self.text_original_adj is not None:
            self.mm_adj = self.mm_image_weight * self.image_original_adj + (1.0 - self.mm_image_weight) * self.text_original_adj
        torch.save(self.mm_adj, mm_adj_file)

        if self.v_feat is not None:
            self.image_trs = nn.Linear(self.v_feat.shape[1], self.embedding_dim)
        if self.t_feat is not None:
            self.text_trs = nn.Linear(self.t_feat.shape[1], self.embedding_dim)

        self.softmax = nn.Softmax(dim=-1)
        
        self.query_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
        )

        self.query_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
        )
        
        self.gate_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

        self.gate_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

        self.gate_f = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

        self.gate_image_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

        self.gate_text_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

        self.gate_fusion_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Sigmoid()
        )

    def _create_user_social_graph(self):
        
        embeddings_cpu = self.all_embeddings_users.detach().cpu()
        sim_matrix = build_sim(embeddings_cpu)
   
        norm_social_adj = build_knn_normalized_graph(
            sim_matrix, 
            topk=self.uu_k, 
            is_sparse=self.sparse, 
            norm_type='sym'
        )

        return norm_social_adj.to(self.device)

    def pre_epoch_processing(self):
        degree_len = int(self.edge_values.size(0) * self.keep_edge_ratio)   
        degree_idx = torch.multinomial(self.edge_values, degree_len)
        keep_indices = self.edge_indices[:, degree_idx]
        keep_values = self._normalize_adj_m(keep_indices, torch.Size((self.n_users, self.n_items)))
        all_values = torch.cat((keep_values, keep_values))
        keep_indices[1] += self.n_users
        all_indices = torch.cat((keep_indices, torch.flip(keep_indices, [0])), 1)
        self.sub_graph = torch.sparse.FloatTensor(all_indices, all_values, self.norm_adj.shape).to(self.device)

    def _normalize_adj_m(self, indices, adj_size):
        adj = torch.sparse.FloatTensor(indices, torch.ones_like(indices[0]), adj_size)  
        row_sum = 1e-7 + torch.sparse.sum(adj, -1).to_dense() 
        col_sum = 1e-7 + torch.sparse.sum(adj.t(), -1).to_dense()  
        
        r_inv_sqrt = torch.pow(row_sum, -0.5) 
        rows_inv_sqrt = r_inv_sqrt[indices[0]] 
        c_inv_sqrt = torch.pow(col_sum, -0.5)
        cols_inv_sqrt = c_inv_sqrt[indices[1]]
        values = rows_inv_sqrt * cols_inv_sqrt 
        return values
    
    def get_edge_info(self):
        rows = torch.from_numpy(self.interaction_matrix.row)
        cols = torch.from_numpy(self.interaction_matrix.col)
        edges = torch.stack([rows, cols]).type(torch.LongTensor)
        # edge normalized values
        values = self._normalize_adj_m(edges, torch.Size((self.n_users, self.n_items)))
        return edges, values

    def get_norm_adj_mat(self):
        A = sp.dok_matrix((self.n_users + self.n_items,self.n_users + self.n_items), dtype=np.float32)
        inter_M = self.interaction_matrix
        inter_M_t = self.interaction_matrix.transpose()
        user_item_edges = dict(zip(zip(inter_M.row, inter_M.col + self.n_users), [1] * inter_M.nnz))
        item_user_edges = dict(zip(zip(inter_M_t.row + self.n_users, inter_M_t.col), [1] * inter_M_t.nnz))
        all_edges = user_item_edges.copy()
        all_edges.update(item_user_edges)
        for (i, j), val in all_edges.items():
            A[i, j] = val
        sumArr = (A > 0).sum(axis=1)  
        diag = np.array(sumArr.flatten())[0] + 1e-7  
        diag = np.power(diag, -0.5)  
        D = sp.diags(diag) 
        L = D * A * D   
        self.R = L[:self.n_users, self.n_users:]
        L = sp.coo_matrix(L) 
        row = L.row
        col = L.col
        i = torch.LongTensor(np.array([row, col]))
        data = torch.FloatTensor(L.data)
        return torch.sparse.FloatTensor(i, data, torch.Size((self.n_nodes, self.n_nodes)))


    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a scipy sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse.FloatTensor(indices, values, shape)

    def forward(self, adj, train=False):
        if self.v_feat is not None:
            image_feats = self.image_trs(self.image_embedding.weight)
        if self.t_feat is not None:
            text_feats = self.text_trs(self.text_embedding.weight)
        
        denoiser_image_feats, denoiser_text_feats, denoiser_fusion_feats = self.spectral_denoiser(image_feats, text_feats)
      
        image_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_v(denoiser_image_feats))
        text_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_t(denoiser_text_feats))
        fusion_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_f(denoiser_fusion_feats))

        # User-Item View
        item_embeds = self.item_id_embedding.weight
        user_embeds = self.user_embedding.weight
        ego_embeddings = torch.cat([user_embeds, item_embeds], dim=0)
        all_embeddings = [ego_embeddings]
        for i in range(self.n_ui_layers):
            side_embeddings = torch.sparse.mm(adj, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = all_embeddings.mean(dim=1, keepdim=False)
        content_embeds = all_embeddings
        #self.all_embeddings_users1, self.all_embeddings_items2 = torch.split(content_embeds, [self.n_users, self.n_items], dim=0)

        # Item-Item View
        #Image - view
        if self.sparse:
            for i in range(self.n_layers):
                image_item_embeds = torch.sparse.mm(self.image_original_adj, image_item_embeds)
        else:
            for i in range(self.n_layers):
                image_item_embeds = torch.mm(self.image_original_adj, image_item_embeds)
        image_user_embeds = torch.sparse.mm(self.R, image_item_embeds)
        image_embeds = torch.cat([image_user_embeds, image_item_embeds], dim=0)
        # text - view
        if self.sparse:
            for i in range(self.n_layers):
                text_item_embeds = torch.sparse.mm(self.text_original_adj, text_item_embeds)
        else:
            for i in range(self.n_layers):
                text_item_embeds = torch.mm(self.text_original_adj, text_item_embeds)
        text_user_embeds = torch.sparse.mm(self.R, text_item_embeds)
        text_embeds = torch.cat([text_user_embeds, text_item_embeds], dim=0)
        #   Fusion-view
        if self.sparse:
            for i in range(self.n_layers):
                fusion_item_embeds = torch.sparse.mm(self.mm_adj, fusion_item_embeds)
        else:
            for i in range(self.n_layers):
                fusion_item_embeds = torch.mm(self.mm_adj, fusion_item_embeds)
        fusion_user_embeds = torch.sparse.mm(self.R, fusion_item_embeds)
        fusion_embeds = torch.cat([fusion_user_embeds, fusion_item_embeds], dim=0)
       
        fusion_att_v, fusion_att_t = self.query_v(fusion_embeds), self.query_t(fusion_embeds)
        
        fusion_soft_v = self.softmax(fusion_att_v)
        agg_image_embeds = fusion_soft_v * image_embeds
        fusion_soft_t = self.softmax(fusion_att_t)
        agg_text_embeds = fusion_soft_t * text_embeds

        image_prefer = self.gate_image_prefer(content_embeds)
        text_prefer = self.gate_text_prefer(content_embeds)
        fusion_prefer = self.gate_fusion_prefer(content_embeds)
        image_prefer, text_prefer, fusion_prefer = self.dropout(image_prefer), self.dropout(text_prefer), self.dropout(fusion_prefer)

        agg_image_embeds = torch.multiply(image_prefer, agg_image_embeds)
        agg_text_embeds = torch.multiply(text_prefer, agg_text_embeds)
        fusion_embeds = torch.multiply(fusion_prefer, fusion_embeds)

        side_embeds = torch.mean(torch.stack([agg_image_embeds, agg_text_embeds, fusion_embeds]), dim=0)
        all_embeds = content_embeds + side_embeds

        self.all_embeddings_users,self.all_embeddings_items = torch.split(all_embeds, [self.n_users, self.n_items], dim=0)      
        #  u-u view
        if not self.social_adj_created:
            self.social_adj = self._create_user_social_graph()
            self.social_adj_created = True
        social_ego_embeddings = self.all_embeddings_users
        social_all_embeddings = [social_ego_embeddings]
        for i in range(self.n_uu_layers):
            social_ego_embeddings = torch.sparse.mm(self.social_adj, social_ego_embeddings)
            social_all_embeddings.append(social_ego_embeddings)
        social_embeds = torch.mean(torch.stack(social_all_embeddings, dim=1), dim=1, keepdim=False)
        
        all_embeddings_users = self.all_embeddings_users + self.social_reg * social_embeds
        
        
        if train:
            return all_embeddings_users, self.all_embeddings_items, side_embeds, content_embeds

        return all_embeddings_users, self.all_embeddings_items
        
    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)

        regularizer = 1. / 2 * (users ** 2).sum() + 1. / 2 * (pos_items ** 2).sum() + 1. / 2 * (neg_items ** 2).sum()
        regularizer = regularizer / self.batch_size

        maxi = F.logsigmoid(pos_scores - neg_scores)
        mf_loss = -torch.mean(maxi)

        emb_loss = self.reg_weight * regularizer
        reg_loss = 0.0
        return mf_loss, emb_loss, reg_loss

    def InfoNCE(self, view1, view2, temperature):
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
        pos_score = (view1 * view2).sum(dim=-1)
        pos_score = torch.exp(pos_score / temperature)
        ttl_score = torch.matmul(view1, view2.transpose(0, 1))
        ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
        cl_loss = -torch.log(pos_score / ttl_score)
        return torch.mean(cl_loss)

    def calculate_loss(self, interaction):
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]

        # ua_embeddings, ia_embeddings, side_embeds, content_embeds = self.forward(
        #     self.norm_adj, train=True)
        ua_embeddings, ia_embeddings, side_embeds, content_embeds = self.forward(self.sub_graph, train=True)

        u_g_embeddings = ua_embeddings[users]
        pos_i_g_embeddings = ia_embeddings[pos_items]
        neg_i_g_embeddings = ia_embeddings[neg_items]

        batch_mf_loss, batch_emb_loss, batch_reg_loss = self.bpr_loss(u_g_embeddings, pos_i_g_embeddings,
                                                                      neg_i_g_embeddings)

        side_embeds_users, side_embeds_items = torch.split(side_embeds, [self.n_users, self.n_items], dim=0)
        content_embeds_user, content_embeds_items = torch.split(content_embeds, [self.n_users, self.n_items], dim=0)
        cl_loss = self.InfoNCE(side_embeds_items[pos_items], content_embeds_items[pos_items], 0.2) + self.InfoNCE(
            side_embeds_users[users], content_embeds_user[users], 0.2)

        return batch_mf_loss + batch_emb_loss + batch_reg_loss + self.cl_loss * cl_loss

    def full_sort_predict(self, interaction):
        user = interaction[0]

        restore_user_e, restore_item_e = self.forward(self.norm_adj)
        u_embeddings = restore_user_e[user]
        scores = torch.matmul(u_embeddings, restore_item_e.transpose(0, 1))
        return scores