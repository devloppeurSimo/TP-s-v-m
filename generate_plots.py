import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Configuration pour les graphiques
plt.style.use('default')
sns.set_palette("husl")

def generate_iris_pairplot():
    """Génère le pairplot du dataset Iris."""
    print("Génération du pairplot Iris...")
    
    # Chargement des données Iris
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    
    # Création du DataFrame pour seaborn
    import pandas as pd
    df = pd.DataFrame(X, columns=iris.feature_names)
    df['species'] = [iris.target_names[i] for i in y]
    
    # Création du pairplot
    plt.figure(figsize=(12, 10))
    g = sns.pairplot(df, hue='species', diag_kind='hist', markers=['o', 's', 'D'])
    g.fig.suptitle('Pairplot des caractéristiques du dataset Iris', y=1.02, fontsize=16)
    
    plt.tight_layout()
    plt.savefig('iris_pairplot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ iris_pairplot.png généré")

def generate_iris_confusion_matrix():
    """Génère la matrice de confusion pour SVM linéaire sur Iris."""
    print("Génération de la matrice de confusion Iris...")
    
    # Chargement et préparation des données
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    
    # Division train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Normalisation
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Entraînement SVM linéaire
    svm_linear = svm.SVC(kernel='linear', C=1.0, random_state=42)
    svm_linear.fit(X_train_scaled, y_train)
    
    # Prédictions
    y_pred = svm_linear.predict(X_test_scaled)
    
    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    
    # Visualisation
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=iris.target_names, 
                yticklabels=iris.target_names)
    plt.title('Matrice de confusion - SVM linéaire\nDataset Iris', fontsize=14)
    plt.xlabel('Prédictions', fontsize=12)
    plt.ylabel('Vraies étiquettes', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('iris_linear_confusion.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ iris_linear_confusion.png généré")

def generate_iris_decision_boundaries():
    """Génère les frontières de décision pour différents noyaux SVM."""
    print("Génération des frontières de décision...")
    
    # Chargement des données
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    
    # Réduction à 2D avec PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    # Normalisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_pca)
    
    # Différents noyaux à tester
    kernels = ['linear', 'poly', 'rbf']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, kernel in enumerate(kernels):
        # Entraînement du modèle
        if kernel == 'poly':
            clf = svm.SVC(kernel=kernel, degree=3, C=1.0)
        else:
            clf = svm.SVC(kernel=kernel, C=1.0)
        
        clf.fit(X_scaled, y)
        
        # Création de la grille pour la frontière de décision
        h = 0.02
        x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
        y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        
        # Prédictions sur la grille
        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # Affichage
        axes[i].contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdYlBu)
        scatter = axes[i].scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap=plt.cm.RdYlBu, edgecolors='black')
        axes[i].set_title(f'SVM avec noyau {kernel}', fontsize=12)
        axes[i].set_xlabel('Première composante principale')
        axes[i].set_ylabel('Deuxième composante principale')
    
    plt.tight_layout()
    plt.savefig('iris_decision_boundaries.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ iris_decision_boundaries.png généré")

def generate_olivetti_faces():
    """Génère des exemples d'images du dataset Olivetti faces."""
    print("Génération des exemples Olivetti faces...")
    
    # Chargement des données
    faces = datasets.fetch_olivetti_faces()
    X = faces.data
    y = faces.target
    
    # Sélection de quelques exemples
    n_samples = 20
    sample_indices = np.random.choice(len(X), n_samples, replace=False)
    
    # Affichage
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    axes = axes.ravel()
    
    for i, idx in enumerate(sample_indices):
        axes[i].imshow(X[idx].reshape(64, 64), cmap='gray')
        axes[i].set_title(f'Sujet #{y[idx]}', fontsize=10)
        axes[i].axis('off')
    
    plt.suptitle('Exemples d\'images du dataset Olivetti faces', fontsize=16)
    plt.tight_layout()
    plt.savefig('olivetti_faces.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ olivetti_faces.png généré")

def generate_faces_predictions():
    """Génère des exemples de prédictions sur le dataset Olivetti faces."""
    print("Génération des prédictions de visages...")
    
    # Chargement des données
    faces = datasets.fetch_olivetti_faces()
    X = faces.data
    y = faces.target
    
    # Division train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42)
    
    # Réduction de dimension avec PCA
    n_components = 150
    pca = PCA(n_components=n_components, whiten=True, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    # Entraînement du modèle SVM
    clf = svm.SVC(kernel='rbf', C=1000.0, gamma=0.001, random_state=42)
    clf.fit(X_train_pca, y_train)
    
    # Prédictions
    y_pred = clf.predict(X_test_pca)
    
    # Sélection de quelques exemples pour l'affichage
    n_examples = 12
    indices = np.random.choice(len(X_test), n_examples, replace=False)
    
    # Affichage
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    axes = axes.ravel()
    
    for i, idx in enumerate(indices):
        axes[i].imshow(X_test[idx].reshape(64, 64), cmap='gray')
        true_label = y_test[idx]
        pred_label = y_pred[idx]
        color = 'green' if true_label == pred_label else 'red'
        axes[i].set_title(f'Vrai: {true_label}, Prédit: {pred_label}', 
                         fontsize=10, color=color)
        axes[i].axis('off')
    
    plt.suptitle('Exemples de prédictions sur le dataset Olivetti faces', fontsize=16)
    plt.tight_layout()
    plt.savefig('faces_predictions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ faces_predictions.png généré")

def generate_gui_exploration():
    """Génère une capture d'écran simulée de l'interface graphique."""
    print("Génération de l'interface graphique...")
    
    # Génération de données synthétiques
    from sklearn.datasets import make_moons
    X, y = make_moons(n_samples=100, noise=0.1, random_state=42)
    
    # Entraînement d'un SVM
    clf = svm.SVC(kernel='rbf', C=1.0, gamma=0.7)
    clf.fit(X, y)
    
    # Création de la grille pour la frontière de décision
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                        np.arange(y_min, y_max, h))
    
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Création de la figure simulant l'interface
    fig = plt.figure(figsize=(14, 8))
    
    # Zone principale pour le graphique
    ax_main = plt.subplot2grid((4, 6), (0, 2), colspan=4, rowspan=4)
    
    # Affichage de la frontière de décision
    ax_main.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdYlBu)
    scatter = ax_main.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdYlBu, edgecolors='black')
    
    # Affichage des vecteurs de support
    support_vectors = clf.support_vectors_
    ax_main.scatter(support_vectors[:, 0], support_vectors[:, 1], 
                   s=100, facecolors='none', edgecolors='red', linewidth=2)
    
    ax_main.set_title('SVM avec noyau RBF - Dataset Moons', fontsize=14)
    ax_main.set_xlabel('Feature 1')
    ax_main.set_ylabel('Feature 2')
    
    # Simulation des contrôles à gauche
    ax_controls = plt.subplot2grid((4, 6), (0, 0), colspan=2, rowspan=4)
    ax_controls.text(0.1, 0.9, 'Paramètres SVM', fontsize=14, weight='bold', transform=ax_controls.transAxes)
    ax_controls.text(0.1, 0.8, 'Dataset: Moons', fontsize=12, transform=ax_controls.transAxes)
    ax_controls.text(0.1, 0.7, 'Noyau: RBF', fontsize=12, transform=ax_controls.transAxes)
    ax_controls.text(0.1, 0.6, 'C: 1.0', fontsize=12, transform=ax_controls.transAxes)
    ax_controls.text(0.1, 0.5, 'Gamma: 0.7', fontsize=12, transform=ax_controls.transAxes)
    ax_controls.text(0.1, 0.4, f'Vecteurs de support: {len(support_vectors)}', fontsize=12, transform=ax_controls.transAxes)
    ax_controls.text(0.1, 0.3, f'Précision: {clf.score(X, y):.3f}', fontsize=12, transform=ax_controls.transAxes)
    ax_controls.set_xlim(0, 1)
    ax_controls.set_ylim(0, 1)
    ax_controls.axis('off')
    
    plt.tight_layout()
    plt.savefig('gui_exploration.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ gui_exploration.png généré")

def main():
    """Génère tous les graphiques nécessaires pour le rapport."""
    print("Génération de tous les graphiques pour le rapport SVM...")
    print("=" * 60)
    
    try:
        generate_iris_pairplot()
        generate_iris_confusion_matrix()
        generate_iris_decision_boundaries()
        generate_olivetti_faces()
        generate_faces_predictions()
        generate_gui_exploration()
        
        print("=" * 60)
        print("✅ Tous les graphiques ont été générés avec succès !")
        print("\nFichiers créés:")
        print("- iris_pairplot.png")
        print("- iris_linear_confusion.png")
        print("- iris_decision_boundaries.png")
        print("- olivetti_faces.png")
        print("- faces_predictions.png")
        print("- gui_exploration.png")
        
    except Exception as e:
        print(f"❌ Erreur lors de la génération: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()