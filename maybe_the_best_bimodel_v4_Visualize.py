#%%
import joblib
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from sklearn.metrics import r2_score
import pandas as pd
from collections import defaultdict
from lime import lime_tabular
from matplotlib.patches import Patch
# Import your model classes
from maybe_the_best_bimodel_v4_TrainModel import ProteinClusterExpansion

# Set up plotting parameters
size = 25
plt.rc('axes', titlesize=size)
plt.rc('axes', labelsize=size)
plt.rc('xtick', labelsize=size)
plt.rc('ytick', labelsize=size)
plt.rc('legend', fontsize=size)
plt.rc('figure', titlesize=5)
plt.rc('xtick.major', width=3)
plt.rc('ytick.major', width=3)
plt.rc('xtick.major', size=8)
plt.rc('ytick.major', size=8)
plt.rc('xtick.minor', width=1.5)
plt.rc('ytick.minor', width=1.5)
plt.rc('xtick.minor', size=4)
plt.rc('ytick.minor', size=4)
mpl.rcParams['figure.figsize'] = 4, 5
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['lines.linewidth'] = 3
mpl.rcParams['lines.markersize'] = 10

def plot_model_predictions(model_data, model_type, output_dir, gridsize=30):
    """Plot predictions for a single model"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    train_actuals = model_data['train_actuals']
    train_predictions = model_data['train_predictions']
    val_actuals = model_data['val_actuals']
    val_predictions = model_data['val_predictions']
    
    # Get overall min and max for consistent axes
    min_val = min(min(train_actuals), min(val_actuals))
    max_val = max(max(train_actuals), max(val_actuals))
    
    # Add padding
    padding = (max_val - min_val) * 0.05
    min_val -= padding
    max_val += padding
    
    # Common plotting parameters
    plot_params = {
        'gridsize': gridsize,
        'extent': [min_val, max_val, min_val, max_val],
        'bins': 'log',
        'cmap': 'viridis',
        'mincnt': 1
    }
    
    # Training set plot
    hb1 = ax1.hexbin(train_actuals, train_predictions, **plot_params)
    ax1.plot([0, 100], [0, 100], 'r--', label='Perfect prediction')
    ax1.set_xlabel('Actual pLDDT')
    ax1.set_ylabel('Predicted pLDDT')
    ax1.set_title(f'{model_type.capitalize()} Training Set\nR² = {r2_score(train_actuals, train_predictions):.3f}')
    ax1.axis([0, 100, 0, 100])
    ax1.grid(True, alpha=0.3)
    
    cb1 = plt.colorbar(hb1, ax=ax1)
    cb1.set_label('$log_{10}$N [Count]')
    
    # Validation set plot
    hb2 = ax2.hexbin(val_actuals, val_predictions, **plot_params)
    ax2.plot([0, 100], [0, 100], 'r--', label='Perfect prediction')
    ax2.set_xlabel('Actual pLDDT')
    ax2.set_ylabel('Predicted pLDDT')
    ax2.set_title(f'{model_type.capitalize()} Validation Set\nR² = {r2_score(val_actuals, val_predictions):.3f}')
    ax2.axis([0, 100, 0, 100])
    ax2.grid(True, alpha=0.3)
    
    cb2 = plt.colorbar(hb2, ax=ax2)
    cb2.set_label('$log_{10}$N [Count]')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/plddt_predictions_{model_type}.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.show()
    plt.close()

def reconstruct_model(model_data, model_type):
    """Reconstruct a ProteinClusterExpansion model from saved data"""
    model = ProteinClusterExpansion(
        max_interaction_order=model_data['max_interaction_order'],
        model_type=model_data['model_type']
    )
    
    # Restore model attributes
    model.feature_names = model_data['feature_names']
    model.all_features = model_data['all_features']
    model.unique_aas = model_data['unique_aas']
    model.model.model = model_data['model_base']
    
    # Initialize LIME explainer
    model.lime_explainer = lime_tabular.LimeTabularExplainer(
        model_data['last_X_train'].values,
        feature_names=model_data['last_X_train'].columns,
        mode='regression'
    )
    
    return model

def export_lime_results(all_lime_results, output_dir):
    """
    Export LIME results to CSV files and create additional visualizations
    
    Parameters:
    -----------
    all_lime_results : dict
        Dictionary containing LIME results for each model
    output_dir : str
        Directory to save outputs
    """
    # Create DataFrames for positive and negative importances
    pos_features = []
    neg_features = []
    
    for model_name, lime_result in all_lime_results.items():
        for feature_type, features in lime_result['explanation'].items():
            for feature, importance in features:
                feature_data = {
                    'model': model_name,
                    'feature': feature,
                    'importance': importance,
                    'feature_type': feature_type,
                    'abs_importance': abs(importance)
                }
                
                if importance > 0:
                    pos_features.append(feature_data)
                else:
                    neg_features.append(feature_data)
    
    pos_df = pd.DataFrame(pos_features)
    neg_df = pd.DataFrame(neg_features)
    
    # Sort by absolute importance
    pos_df = pos_df.sort_values('abs_importance', ascending=False)
    neg_df = neg_df.sort_values('abs_importance', ascending=False)
    
    # Export to CSV
    pos_df.to_csv(f"{output_dir}/positive_importances.csv", index=False)
    neg_df.to_csv(f"{output_dir}/negative_importances.csv", index=False)
    
    # Create combined visualization of top 10 positive and negative features
    plt.figure(figsize=(15, 10))
    
    # Get top 10 features from each category
    top_pos = pos_df.groupby('feature')['importance'].mean().nlargest(10)
    top_neg = neg_df.groupby('feature')['importance'].mean().nsmallest(10)
    
    # Combine top features
    all_top_features = pd.concat([top_pos, top_neg])
    feature_colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in all_top_features]
    
    # Create bar plot
    bars = plt.bar(range(len(all_top_features)), all_top_features, color=feature_colors)
    
    # Customize plot
    plt.xticks(range(len(all_top_features)), all_top_features.index, rotation=45, ha='right')
    plt.xlabel('Features')
    plt.ylabel('Mean Importance')
    plt.title('Top 10 Positive and Negative Feature Importances Across Models')
    plt.grid(True, alpha=0.3)
    
    # Add legend
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ecc71', label='Positive Impact'),
        Patch(facecolor='#e74c3c', label='Negative Impact')
    ]
    plt.legend(handles=legend_elements)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/top_features_importance.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.close()
    
    # Create model comparison visualization
    plt.figure(figsize=(15, 10))
    
    # Get top 10 features by absolute importance across all models
    all_features = pd.concat([pos_df, neg_df])
    top_features = all_features.groupby('feature')['abs_importance'].mean().nlargest(10).index
    
    # Create comparison plot
    feature_importance_by_model = pd.pivot_table(
        all_features[all_features['feature'].isin(top_features)],
        values='importance',
        index='feature',
        columns='model',
        aggfunc='first'
    )
    
    # Plot with different colors for each model
    bar_width = 0.25
    r1 = np.arange(len(top_features))
    r2 = [x + bar_width for x in r1]
    r3 = [x + bar_width for x in r2]
    
    plt.bar(r1, feature_importance_by_model['xgboost'], width=bar_width, label='XGBoost', color='#3498db')
    plt.bar(r2, feature_importance_by_model['randomforest'], width=bar_width, label='Random Forest', color='#2ecc71')
    plt.bar(r3, feature_importance_by_model['neuralnetwork'], width=bar_width, label='Neural Network', color='#e74c3c')
    
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title('Top 10 Feature Importances by Model')
    plt.xticks([r + bar_width for r in range(len(top_features))], top_features, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_feature_comparison.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.show()
    plt.close()
    
    return pos_df, neg_df

def summarize_lime_across_models(all_lime_results, output_dir):
    """
    Summarize and compare LIME explanations across all models
    
    Parameters:
    -----------
    all_lime_results : dict
        Dictionary containing LIME results for each model
    output_dir : str
        Directory to save visualization outputs
    """
    # Create DataFrame to store all feature importances
    all_features = pd.DataFrame()
    
    # Collect feature importances from all models
    for model_name, lime_result in all_lime_results.items():
        model_features = []
        
        for feature_type, features in lime_result['explanation'].items():
            for feature, importance in features:
                model_features.append({
                    'model': model_name,
                    'feature': feature,
                    'importance': importance,
                    'feature_type': feature_type,
                    'abs_importance': abs(importance)
                })
        
        model_df = pd.DataFrame(model_features)
        all_features = pd.concat([all_features, model_df])
    
    # Calculate feature statistics across models
    feature_stats = all_features.groupby('feature').agg({
        'importance': ['mean', 'std', 'count'],
        'abs_importance': 'mean',
        'feature_type': 'first'
    }).reset_index()
    
    feature_stats.columns = ['feature', 'mean_importance', 'std_importance', 'model_count', 'mean_abs_importance', 'feature_type']
    
    # Sort by absolute importance
    feature_stats = feature_stats.sort_values('mean_abs_importance', ascending=False)
    
    # Calculate agreement score (higher score means more agreement across models)
    feature_stats['agreement_score'] = 1 - (feature_stats['std_importance'] / feature_stats['mean_abs_importance'].abs())
    
    # Print summary
    print("\nLIME Analysis Summary Across Models")
    print("-" * 50)
    
    # Export detailed LIME results
    print("\nExporting detailed LIME results...")
    pos_df, neg_df = export_lime_results(all_lime_results, output_dir)
    
    # Top consistent features (high agreement, present in all models)
    consistent_features = feature_stats[
        (feature_stats['model_count'] == 3) & 
        (feature_stats['agreement_score'] > 0.7)
    ].head(10)
    
    print("\nTop 10 Most Consistent Important Features Across All Models:")
    for _, row in consistent_features.iterrows():
        print(f"{row['feature']}: {row['mean_importance']:.4f} (±{row['std_importance']:.4f})")
    
    # Feature type summary
    print("\nFeature Type Summary:")
    type_summary = feature_stats.groupby('feature_type').agg({
        'mean_abs_importance': 'mean',
        'model_count': 'mean',
        'agreement_score': 'mean'
    })
    print(type_summary)
    
    # Create visualization of feature importance comparison
    plt.figure(figsize=(15, 8))
    
    # Get top 20 features by absolute importance
    top_features = feature_stats.head(20)
    
    # Plot feature importances with error bars
    plt.errorbar(
        range(len(top_features)),
        top_features['mean_importance'],
        yerr=top_features['std_importance'],
        fmt='o',
        capsize=5,
        capthick=2,
        elinewidth=2,
        markersize=8
    )
    
    plt.xticks(range(len(top_features)), top_features['feature'], rotation=45, ha='right')
    plt.xlabel('Features')
    plt.ylabel('Mean Importance')
    plt.title('Top 20 Feature Importances Across Models')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/lime_feature_comparison.svg", dpi=300, format='svg', bbox_inches='tight')
    plt.show()
    plt.close()
    
    return feature_stats

def plot_lime_position_heatmap(all_lime_results, output_dir):
    for model_name, lime_result in all_lime_results.items():
        pos_matrix = np.zeros((10, 10))
        neg_matrix = np.zeros((10, 10))
        pairs_text = defaultdict(list)
        
        if 'explanation' in lime_result:
            for feature_type, features in lime_result['explanation'].items():
                for feature, importance in features:
                    if 'pair_pos' in feature:
                        parts = feature.split('_')
                        positions = []
                        aas = []
                        
                        for i, part in enumerate(parts):
                            if part.startswith('pos'):
                                pos = int(part.replace('pos', ''))
                                positions.append(pos)
                                if i + 1 < len(parts):
                                    aas.append(parts[i + 1][0])
                        
                        if len(positions) == 2 and len(aas) == 2:
                            pos1, pos2 = positions
                            aa1, aa2 = aas
                            
                            if 1 <= pos1 <= 10 and 1 <= pos2 <= 10:
                                if importance > 0:
                                    i, j = min(pos1-1, pos2-1), max(pos1-1, pos2-1)
                                    pos_matrix[i, j] += importance
                                    pairs_text[(i, j)].append(f"({aa1},{aa2})")
                                else:
                                    i, j = max(pos1-1, pos2-1), min(pos1-1, pos2-1)
                                    neg_matrix[i, j] += importance
                                    pairs_text[(i, j)].append(f"({aa1},{aa2})")

        combined_matrix = pos_matrix + neg_matrix
        
        plt.figure(figsize=(12, 10))
        max_abs_val = max(1.0, np.max(np.abs(combined_matrix)))
        
        im = plt.imshow(combined_matrix, 
                       cmap='RdBu_r',
                       aspect='equal',
                       vmin=-max_abs_val,
                       vmax=max_abs_val)
        
        # Add value and amino acid pair annotations
        for i in range(10):
            for j in range(10):
                if abs(combined_matrix[i, j]) > 0:
                    aa_pairs = pairs_text[(i,j)]
                    if len(aa_pairs) <= 3:
                        pairs_str = "\n".join(aa_pairs)
                    else:
                        pairs_str = f"{aa_pairs[0]}\n{aa_pairs[1]}\n{aa_pairs[2]}\n+{len(aa_pairs)-3}"
                    
                    text = f'{combined_matrix[i, j]:.1f}\n{pairs_str}'
                    plt.text(j, i, text,
                           ha='center', va='center',
                           color='black' if abs(combined_matrix[i, j]) < max_abs_val/2 else 'white',
                           fontsize=8)
        
        cbar = plt.colorbar(im)
        cbar.set_label('LIME Importance', size=14)
        plt.title(f'{model_name.capitalize()} Position Pair Importance', pad=20, size=16)
        plt.xlabel('First Position', size=14)
        plt.ylabel('Second Position', size=14)
        plt.xticks(range(10), range(1, 11), size=12)
        plt.yticks(range(10), range(1, 11), size=12)
        plt.grid(True, which='major', color='black', linestyle='-', linewidth=0.5, alpha=0.2)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/lime_position_heatmap_{model_name}.svg", 
                   dpi=300, format='svg', bbox_inches='tight')
        plt.show()
        plt.close()


def plot_lime_aa_positions(all_lime_results, output_dir):
    """
    Create a plot showing amino acid pairs with their positions and LIME importance.
    Each amino acid is plotted at its actual position on x-axis, connected by lines.
    
    Parameters:
    -----------
    all_lime_results : dict
        Dictionary containing LIME results for each model
    output_dir : str
        Directory to save visualization outputs
    """
    for model_name, lime_result in all_lime_results.items():
        plt.figure(figsize=(15, 10))
        
        if 'explanation' in lime_result:
            for feature_type, features in lime_result['explanation'].items():
                for feature, importance in features:
                    if 'pair_pos' in feature:
                        parts = feature.split('_')
                        current_positions = []
                        current_aas = []
                        
                        for i, part in enumerate(parts):
                            if part.startswith('pos'):
                                pos = int(part.replace('pos', ''))
                                current_positions.append(pos)
                                if i + 1 < len(parts):
                                    current_aas.append(parts[i + 1][0])
                        
                        if len(current_positions) == 2 and len(current_aas) == 2:
                            pos1, pos2 = current_positions
                            aa1, aa2 = current_aas
                            
                            if 1 <= pos1 <= 10 and 1 <= pos2 <= 10:
                                # Determine color based on importance
                                color = 'red' if importance > 0 else 'blue'
                                alpha = min(abs(importance) / 10.0, 1.0)  # Scale alpha with importance
                                
                                # Plot line connecting the pair
                                plt.plot([pos1, pos2], [importance, importance], 
                                       color=color, alpha=0.2, linewidth=1)
                                
                                # Plot amino acids at their positions
                                plt.text(pos1, importance, aa1,
                                       ha='center', va='bottom' if importance > 0 else 'top',
                                       color=color, fontsize=8)
                                plt.text(pos2, importance, aa2,
                                       ha='center', va='bottom' if importance > 0 else 'top',
                                       color=color, fontsize=8)
                                
                                # Add position pair and importance as annotation
                                mid_pos = (pos1 + pos2) / 2
                                plt.text(mid_pos, importance, 
                                       f'{pos1}-{pos2}\n{importance:.1f}',
                                       ha='center', va='center',
                                       color=color, fontsize=6,
                                       bbox=dict(facecolor='white', 
                                               edgecolor='none',
                                               alpha=0.7,
                                               pad=0.5))

        # Customize plot
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        plt.grid(True, alpha=0.3)
        plt.xlabel('Position')
        plt.ylabel('LIME Importance')
        plt.title(f'{model_name.capitalize()} Position Pair Importance')
        
        # Set x-axis ticks to positions 1-10
        plt.xticks(range(1, 11))
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.5, label='Positive Impact'),
            Patch(facecolor='blue', alpha=0.5, label='Negative Impact')
        ]
        plt.legend(handles=legend_elements)
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(f"{output_dir}/lime_aa_positions_{model_name}.svg",
                   dpi=300, format='svg', bbox_inches='tight')
        plt.show()
        plt.close()

def plot_lime_aa_positions_colored(all_lime_results, output_dir):
    """
    Create a plot showing amino acid pairs with their positions and LIME importance.
    Amino acids are colored based on their physical properties.
    
    Parameters:
    -----------
    all_lime_results : dict
        Dictionary containing LIME results for each model
    output_dir : str
        Directory to save visualization outputs
    """
    # Define amino acid properties and their colors
    aa_properties = {
        # Hydrophobic (yellow)
        'A': '#FFD700', 'V': '#FFD700', 'I': '#FFD700', 'L': '#FFD700', 
        'M': '#FFD700', 'F': '#FFD700', 'W': '#FFD700',
        # Positively charged (blue)
        'R': '#4169E1', 'K': '#4169E1', 'H': '#4169E1',
        # Negatively charged (red)
        'D': '#FF4500', 'E': '#FF4500',
        # Polar uncharged (green)
        'S': '#32CD32', 'T': '#32CD32', 'N': '#32CD32', 'Q': '#32CD32',
        # Special cases (purple/gray)
        'C': '#9370DB', 'G': '#808080', 'P': '#808080', 'Y': '#9370DB'
    }
    
    for model_name, lime_result in all_lime_results.items():
        plt.figure(figsize=(12, 20))  # Adjusted dimensions to be taller and narrower
        
        if 'explanation' in lime_result:
            for feature_type, features in lime_result['explanation'].items():
                for feature, importance in features:
                    if 'pair_pos' in feature:
                        parts = feature.split('_')
                        current_positions = []
                        current_aas = []
                        
                        for i, part in enumerate(parts):
                            if part.startswith('pos'):
                                pos = int(part.replace('pos', ''))
                                current_positions.append(pos)
                                if i + 1 < len(parts):
                                    current_aas.append(parts[i + 1][0])
                        
                        if len(current_positions) == 2 and len(current_aas) == 2:
                            pos1, pos2 = current_positions
                            aa1, aa2 = current_aas
                            
                            if 1 <= pos1 <= 10 and 1 <= pos2 <= 10:
                                # Plot line connecting the pair
                                # line_color = 'red' if importance > 0 else 'blue'
                                line_color = 'black'
                                plt.plot([pos1, pos2], [importance, importance], 
                                       color=line_color, alpha=0.2, linewidth=1)
                                
                                # Plot amino acids with property-based colors
                                for pos, aa in [(pos1, aa1), (pos2, aa2)]:
                                    plt.text(pos, importance, aa,
                                           ha='center', va='bottom' if importance > 0 else 'top',
                                           color=aa_properties[aa], fontsize=10, 
                                           fontweight='bold',
                                           bbox=dict(facecolor='white', 
                                                   edgecolor='none',
                                                   alpha=0.7,
                                                   pad=0.1))
                                
                                # Add position pair and importance as annotation
                                # mid_pos = (pos1 + pos2) / 2
                                # plt.text(mid_pos, importance, 
                                #        f'{pos1}-{pos2}\n{importance:.1f}',
                                #        ha='center', va='center',
                                #        color=line_color, fontsize=6,
                                #        bbox=dict(facecolor='white', 
                                #                edgecolor='none',
                                #                alpha=0.7,
                                #                pad=0.5))

        # Customize plot
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        plt.grid(True, alpha=0.3)
        plt.xlabel('Position')
        plt.ylabel('LIME Importance')
        plt.title(f'{model_name.capitalize()} Position Pair Importance')
        
        # Set x-axis ticks to positions 1-10
        plt.xticks(range(1, 11))
        
        # Add legend for amino acid properties
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#FFD700', label='Hydrophobic (A,V,I,L,M,F,W)'),
            Patch(facecolor='#4169E1', label='Positive (R,K,H)'),
            Patch(facecolor='#FF4500', label='Negative (D,E)'),
            Patch(facecolor='#32CD32', label='Polar (S,T,N,Q)'),
            Patch(facecolor='#9370DB', label='Special (C,Y)'),
            Patch(facecolor='#808080', label='Special (G,P)')]
            # Patch(facecolor='red', alpha=0.5, label='Positive Impact'),
            # Patch(facecolor='blue', alpha=0.5, label='Negative Impact')
        
        plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(f"{output_dir}/lime_aa_positions_colored_{model_name}.svg",
                   dpi=300, format='svg', bbox_inches='tight')
        plt.show()
        plt.close()

def plot_lime_aa_positions_split(all_lime_results, output_dir):
    """
    Create two subplots showing amino acid pairs with positive and negative LIME importance separately.
    Amino acids are colored based on their physical properties.
    
    Parameters:
    -----------
    all_lime_results : dict
        Dictionary containing LIME results for each model
    output_dir : str
        Directory to save visualization outputs
    """
    # Define amino acid properties and their colors
    aa_properties = {
        # Hydrophobic (yellow)
        'A': '#FFD700', 'V': '#FFD700', 'I': '#FFD700', 'L': '#FFD700', 
        'M': '#FFD700', 'F': '#FFD700', 'W': '#FFD700',
        # Positively charged (blue)
        'R': '#4169E1', 'K': '#4169E1', 'H': '#4169E1',
        # Negatively charged (red)
        'D': '#FF4500', 'E': '#FF4500',
        # Polar uncharged (green)
        'S': '#32CD32', 'T': '#32CD32', 'N': '#32CD32', 'Q': '#32CD32',
        # Special cases (purple/gray)
        'C': '#9370DB', 'G': '#808080', 'P': '#808080', 'Y': '#9370DB'
    }
    
    for model_name, lime_result in all_lime_results.items():
        # Create figure with two subplots
        fig, (ax_pos, ax_neg) = plt.subplots(2, 1, figsize=(12, 24), height_ratios=[1, 1])
        
        if 'explanation' in lime_result:
            for feature_type, features in lime_result['explanation'].items():
                for feature, importance in features:
                    if 'pair_pos' in feature:
                        parts = feature.split('_')
                        current_positions = []
                        current_aas = []
                        
                        for i, part in enumerate(parts):
                            if part.startswith('pos'):
                                pos = int(part.replace('pos', ''))
                                current_positions.append(pos)
                                if i + 1 < len(parts):
                                    current_aas.append(parts[i + 1][0])
                        
                        if len(current_positions) == 2 and len(current_aas) == 2:
                            pos1, pos2 = current_positions
                            aa1, aa2 = current_aas
                            
                            if 1 <= pos1 <= 10 and 1 <= pos2 <= 10:
                                # Select appropriate subplot based on importance
                                ax = ax_pos if importance > 0 else ax_neg
                                importance_abs = abs(importance) if importance < 0 else importance
                                
                                # Plot line connecting the pair
                                ax.plot([pos1, pos2], [importance_abs, importance_abs], 
                                      color='lightgray', alpha=0.2, linewidth=1)
                                
                                # Plot amino acids with property-based colors
                                for pos, aa in [(pos1, aa1), (pos2, aa2)]:
                                    ax.text(pos, importance_abs, aa,
                                          ha='center', va='bottom',
                                          color=aa_properties[aa], fontsize=10, 
                                          fontweight='bold',
                                          bbox=dict(facecolor='white', 
                                                  edgecolor='none',
                                                  alpha=0.7,
                                                  pad=0.1))
                                
                                # Add position pair and importance as annotation
                                # mid_pos = (pos1 + pos2) / 2
                                # ax.text(mid_pos, importance_abs, 
                                #       f'{pos1}-{pos2}\n{importance:.1f}',
                                #       ha='center', va='center',
                                #       color='gray', fontsize=6,
                                #       bbox=dict(facecolor='white', 
                                #               edgecolor='none',
                                #               alpha=0.7,
                                #               pad=0.5))

        # Customize positive subplot
        ax_pos.set_ylim(0, 18)
        ax_pos.grid(True, alpha=0.3)
        ax_pos.set_xticks(range(1, 11))
        ax_pos.set_xlabel('Position')
        ax_pos.set_ylabel('LIME Importance (Positive)')
        ax_pos.set_title(f'{model_name.capitalize()} Position Pair Importance (Positive)')

        # Customize negative subplot
        ax_neg.set_ylim(0, 18)  # Will show as 0 to -18 after inversion
        ax_neg.grid(True, alpha=0.3)
        ax_neg.set_xticks(range(1, 11))
        ax_neg.set_xlabel('Position')
        ax_neg.set_ylabel('LIME Importance (Negative)')
        ax_neg.set_title(f'{model_name.capitalize()} Position Pair Importance (Negative)')
        ax_neg.invert_yaxis()  # Invert y-axis for negative values
        
        # Add shared legend
        legend_elements = [
            Patch(facecolor='#FFD700', label='Hydrophobic (A,V,I,L,M,F,W)'),
            Patch(facecolor='#4169E1', label='Positive (R,K,H)'),
            Patch(facecolor='#FF4500', label='Negative (D,E)'),
            Patch(facecolor='#32CD32', label='Polar (S,T,N,Q)'),
            Patch(facecolor='#9370DB', label='Special (C,Y)'),
            Patch(facecolor='#808080', label='Special (G,P)')
        ]
        fig.legend(handles=legend_elements, bbox_to_anchor=(1.05, 0.5), loc='center left')
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(f"{output_dir}/lime_aa_positions_split_{model_name}.svg",
                   dpi=300, format='svg', bbox_inches='tight')
        plt.show()
        plt.close()


def plot_lime_aa_positions_enhanced(all_lime_results, output_dir):
    """
    Create enhanced visualization of amino acid pairs with improved font scaling.
    """
    aa_properties = {
        # Hydrophobic (yellow)
        'A': ('#FFD700', 'HB'), 'V': ('#FFD700', 'HB'), 'I': ('#FFD700', 'HB'), 
        'L': ('#FFD700', 'HB'), 'M': ('#FFD700', 'HB'), 'F': ('#FFD700', 'HB'), 
        'W': ('#FFD700', 'HB'),
        # Positively charged (blue)
        'R': ('#4169E1', 'PC'), 'K': ('#4169E1', 'PC'), 'H': ('#4169E1', 'PC'),
        # Negatively charged (red)
        'D': ('#FF4500', 'NC'), 'E': ('#FF4500', 'NC'),
        # Polar uncharged (green)
        'S': ('#32CD32', 'PU'), 'T': ('#32CD32', 'PU'), 'N': ('#32CD32', 'PU'), 
        'Q': ('#32CD32', 'PU'),
        # Special cases (purple/gray)
        'C': ('#9370DB', 'SP'), 'Y': ('#9370DB', 'SP'), 
        'G': ('#808080', 'SP'), 'P': ('#808080', 'SP')
    }

    def get_scaled_fontsize(importance, base_size=16, max_size=30):
        """Calculate font size based on importance value"""
        abs_importance = abs(importance)
        # Using a more pronounced scaling factor
        scale = abs_importance / np.max(importance)  # Normalize by max value
        size_range = max_size - base_size
        return base_size + (scale * size_range)

    for model_name, lime_result in all_lime_results.items():
        fig, (ax_pos, ax_neg) = plt.subplots(2, 1, figsize=(15, 24), height_ratios=[1, 1])
        
        # Plot function for both subplots
        def plot_pairs(ax, pairs, is_positive=True):
            for pair in pairs:
                importance = pair['importance'] if is_positive else abs(pair['importance'])
                
                # Scale line width based on importance
                linewidth = 0.5 + (importance / 18.0) * 2
                alpha = 0.1 + (importance / 18.0) * 0.4
                
                # Draw curved connection line
                curve = mpl.patches.ConnectionPatch(
                    xyA=(pair['pos1'], importance),
                    xyB=(pair['pos2'], importance),
                    coordsA='data', coordsB='data',
                    axesA=ax, axesB=ax,
                    arrowstyle='-',
                    linewidth=linewidth,
                    alpha=alpha,
                    color='gray',
                    connectionstyle=f"arc3,rad={0.1 if pair['pos2'] > pair['pos1'] else -0.1}"
                )
                ax.add_patch(curve)
                
                # Get scaled font size
                fontsize = get_scaled_fontsize(importance)
                
                # Plot amino acids with scaled font size
                for pos, aa in [(pair['pos1'], pair['aa1']), (pair['pos2'], pair['aa2'])]:
                    ax.text(pos, importance, aa,
                           ha='center', va='center',
                           color=aa_properties[aa][0],
                           fontsize=fontsize,  # Use scaled font size
                           fontweight='bold',
                           bbox=dict(facecolor='white',
                                   edgecolor='none',
                                   alpha=0.8,
                                   pad=0.1))
                
                # Add pair info with smaller, fixed font size
                mid_pos = (pair['pos1'] + pair['pos2']) / 2
                # ax.text(mid_pos, importance + 0.3,
                #        f"{pair['pos1']}-{pair['pos2']}\n{importance:.1f}",
                #        ha='center', va='bottom',
                #        color='gray',
                #        fontsize=6,
                #        bbox=dict(facecolor='white',
                #                edgecolor='none',
                #                alpha=0.8,
                #                pad=0.1))

        # Process and sort pairs
        pos_pairs = []
        neg_pairs = []
        
        if 'explanation' in lime_result:
            for feature_type, features in lime_result['explanation'].items():
                for feature, importance in features:
                    if 'pair_pos' in feature:
                        parts = feature.split('_')
                        positions = []
                        aas = []
                        
                        for i, part in enumerate(parts):
                            if part.startswith('pos'):
                                pos = int(part.replace('pos', ''))
                                positions.append(pos)
                                if i + 1 < len(parts):
                                    aas.append(parts[i + 1][0])
                        
                        if len(positions) == 2 and len(aas) == 2:
                            pos1, pos2 = positions
                            aa1, aa2 = aas
                            
                            if 1 <= pos1 <= 10 and 1 <= pos2 <= 10:
                                pair_info = {
                                    'pos1': pos1, 'pos2': pos2,
                                    'aa1': aa1, 'aa2': aa2,
                                    'importance': importance,
                                    'property1': aa_properties[aa1][1],
                                    'property2': aa_properties[aa2][1]
                                }
                                if importance > 6:
                                    pos_pairs.append(pair_info)
                                elif importance < 6:
                                    neg_pairs.append(pair_info)
        
        # Sort pairs by absolute importance
        pos_pairs.sort(key=lambda x: abs(x['importance']), reverse=True)
        neg_pairs.sort(key=lambda x: abs(x['importance']), reverse=True)
        
        # Plot pairs
        plot_pairs(ax_pos, pos_pairs, True)
        plot_pairs(ax_neg, neg_pairs, False)
        
        # Add top pairs annotation
        def add_top_pairs(ax, pairs, y_pos):
            top_text = "Top 5 Most Important Pairs:\n"
            for i, pair in enumerate(pairs[:5], 1):
                prop_combo = f"{pair['property1']}-{pair['property2']}"
                top_text += f"{i}. {pair['aa1']}{pair['pos1']}-{pair['aa2']}{pair['pos2']} ({prop_combo}): {pair['importance']:.1f}\n"
            ax.text(1.02, y_pos, top_text,
                   transform=ax.transAxes,
                   fontsize=10,
                   verticalalignment='top',
                   bbox=dict(facecolor='white', alpha=0.8))
        
        add_top_pairs(ax_pos, pos_pairs, 0.95)
        add_top_pairs(ax_neg, neg_pairs, 0.95)
        
        # Customize subplots
        for ax, title in [(ax_pos, "Positive"), (ax_neg, "Negative")]:
            # ax.set_ylim(0, 18)
            ax.set_ylim(6, 18)
            ax.grid(True, alpha=0.3)
            ax.set_xticks(range(1, 12))
            ax.set_xlabel('Position')
            ax.set_ylabel(f'LIME Importance ({title})')
            ax.set_title(f'{model_name.capitalize()} Position Pair Importance ({title})')
        
        # Invert negative subplot
        ax_neg.invert_yaxis()
        
        # Add legend
        legend_elements = [
            Patch(facecolor='#FFD700', label='Hydrophobic (HB: A,V,I,L,M,F,W)'),
            Patch(facecolor='#4169E1', label='Positive Charged (PC: R,K,H)'),
            Patch(facecolor='#FF4500', label='Negative Charged (NC: D,E)'),
            Patch(facecolor='#32CD32', label='Polar Uncharged (PU: S,T,N,Q)'),
            Patch(facecolor='#9370DB', label='Special (SP: C,Y)'),
            Patch(facecolor='#808080', label='Special (SP: G,P)')
        ]
        fig.legend(handles=legend_elements, 
                  bbox_to_anchor=(1.02, 0.5),
                  loc='center left',
                  title='Amino Acid Properties')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/lime_aa_positions_enhanced_{model_name}.svg",
                   dpi=300, format='svg',
                   bbox_inches='tight')
        plt.show()
        plt.close()

def analyze_and_plot_models(models_dir, test_sequence, output_dir):
    """Analyze models using LIME and create comparison plots"""
    model_types = ['xgboost', 'randomforest', 'neuralnetwork']
    all_lime_results = {}
    
    for model_type in model_types:
        # Load model data
        model_data = joblib.load(f"{models_dir}/{model_type}_model.joblib")
        
        # Plot predictions
        plot_model_predictions(model_data, model_type, output_dir)
        
        # Reconstruct model for LIME analysis
        model = reconstruct_model(model_data, model_type)
        
        # Print LIME analysis
        print(f"\n{'-'*50}")
        print(f"{model_type.upper()} Model LIME Analysis")
        print(f"{'-'*50}")
        
        result = model.predict_sequence(test_sequence, explain=True)
        all_lime_results[model_type] = result
        
        print(f"\nPrediction for sequence: {result['sequence']}")
        print(f"Predicted pLDDT: {result['predicted_plddt']:.2f}")
        
        if 'explanation' in result:
            print("\nLocal Feature Importance (LIME explanation):")
            for feature_type, features in result['explanation'].items():
                if features:
                    print(f"\n{feature_type.replace('_', ' ').title()}:")
                    for feature, importance in features:
                        print(f"{feature}: {importance:.4f}")
        
        # Print metrics
        print("\nModel Performance Metrics:")
        metrics = model_data['metrics']
        for metric_name, value in metrics.items():
            if metric_name != 'CV_Results':
                print(f"{metric_name}: {value:.4f}")
    
    # Summarize LIME results across all models
    print("\nGenerating cross-model LIME analysis...")
    feature_stats = summarize_lime_across_models(all_lime_results, output_dir)
    plot_lime_position_heatmap(all_lime_results, output_dir)
    # plot_lime_aa_positions(all_lime_results, output_dir)
    # plot_lime_aa_positions_colored(all_lime_results, output_dir)
    # plot_lime_aa_positions_split(all_lime_results, output_dir)
    plot_lime_aa_positions_enhanced(all_lime_results, output_dir)

def main():
    # Define paths
    models_dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_LIB1_figure/'
    output_dir = '/Users/szu-hsuan/Dropbox/CSU/Tagteam/mBG17/out.mBG17_comb_library_001_LIB1_figure/'
    test_sequence = "DDFSKQLQQS"
    
    # Analyze and visualize
    analyze_and_plot_models(models_dir, test_sequence, output_dir)

if __name__ == "__main__":
    main()
#%%