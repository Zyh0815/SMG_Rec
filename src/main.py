import os
import argparse
from utils.quick_start import quick_start
os.environ['NUMEXPR_MAX_THREADS'] = '48'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', type=str, default='SMG_Rec', help='name of models')
    base_config_dict = {
        'gpu_id': 0,
        'embedding_size': 64,
        'n_layers': 1,
        'learning_rate_scheduler': [0.96,50],
        'learning_rate': 0.001,
        'lambda_coeff': 0.9,
        'temperature': 0.2,
    }
    dataset_configs = {
        'baby': { 
            'n_ui_layers': [4],
            'reg_weight': [1e-04],
            'cl_loss': [0.01],
            'dropout_rate' : [0],
            'knn_k': [25],   
            'mm_image_weight': [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1],
            'keep_edge_ratio': [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1],
            'uu_k': [5,10,15,20],
            'n_uu_layers': [1,2,3,4],
            'social_reg': [0.1,0.4,0.7,1],
        },
        'sports': {
            'n_ui_layers': [3],
            'reg_weight': [1e-04],
            'cl_loss': [0.01],
            'dropout_rate': [0],
            'knn_k': [10], 
            'mm_image_weight': [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1],
            'keep_edge_ratio': [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1],
            'uu_k': [5,10,15,20],
            'n_uu_layers': [1,2,3,4],
            'social_reg': [0.1,0.4,0.7,1],
        },
        'clothing': {
            'n_ui_layers': [3],
            'reg_weight': [1e-05],
            'cl_loss': [0.02],
            'dropout_rate': [0],
            'knn_k': [15], 
            'mm_image_weight': [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1],
            'keep_edge_ratio': [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1],
            'uu_k': [5,10,15,20],
            'n_uu_layers': [1,2,3,4],
            'social_reg': [0.1,0.4,0.7,1],
        }   
    }
    args, _ = parser.parse_known_args()
    datasets = ['baby','sports','clothing']
    for dataset in datasets:
        current_config = base_config_dict.copy()
        current_config.update(dataset_configs.get(dataset, {}))
        quick_start(model=args.model, dataset=dataset, config_dict=current_config, save_model=True)


