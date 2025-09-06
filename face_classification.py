import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import time


def load_face_data():
    """Charge le dataset Olivetti faces."""
    faces = datasets.fetch_olivetti_faces()
    X = faces.data
    y = faces.target
    
    print(f"Forme des données: {X.shape}")
    print(f"Nombre de classes: {len(np.unique(y))}")
    
    return X, y, faces


def plot_gallery(images, titles, h, w, n_row=3, n_col=4):
    """Affiche une galerie d'images."""
    plt.figure(figsize=(1.8 * n_col, 2.4 * n_row))
    plt.subplots_adjust(bottom=0, left=.01, right=.99, top=.90, hspace=.35)
    for i in range(min(n_row * n_col, len(images))):
        plt.subplot(n_row, n_col, i + 1)
        plt.imshow(images[i].reshape((h, w)), cmap=plt.cm.gray)
        plt.title(titles[i], size=12)
        plt.xticks(())
        plt.yticks(())
    plt.tight_layout()


def visualize_faces(X, y, n_samples=12):
    """Visualise quelques exemples du dataset de visages."""
    # Génération des titres
    titles = [f'Sujet #{i}' for i in y[:n_samples]]
    
    # Affichage des visages
    plot_gallery(X[:n_samples], titles, h=64, w=64)
    plt.suptitle("Exemples d'images du dataset Olivetti faces", fontsize=16)
    plt.show()


def train_face_classifier(X, y, n_components=150, kernel='rbf', C=1000.0, gamma=0.001):
    """Entraîne un classifieur SVM pour la reconnaissance de visages."""
    # Division des données en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42)
    
    print("Réduction de dimension avec PCA...")
    t0 = time.time()
    
    # Réduction de dimension avec PCA
    pca = PCA(n_components=n_components, whiten=True)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    print(f"Fait en {time.time() - t0:.3f}s")
    print(f"Variance expliquée: {np.sum(pca.explained_variance_ratio_):.2f}")
    
    print("\nEntraînement du classifieur SVM...")
    t0 = time.time()
    
    # Création et entraînement du modèle SVM
    clf = svm.SVC(kernel=kernel, C=C, gamma=gamma)
    clf.fit(X_train_pca, y_train)
    
    print(f"Fait en {time.time() - t0:.3f}s")
    
    # Prédictions sur l'ensemble de test
    y_pred = clf.predict(X_test_pca)
    
    # Évaluation du modèle
    accuracy = metrics.accuracy_score(y_test, y_pred)
    print(f"Précision du SVM pour la classification de visages: {accuracy:.4f}")
    
    # Rapport de classification
    print("\nRapport de classification:")
    print(metrics.classification_report(y_test, y_pred))
    
    # Matrice de confusion
    cm = metrics.confusion_matrix(y_test, y_pred)
    
    return clf, pca, X_train, X_test, y_train, y_test, y_pred, accuracy, cm


def visualize_predictions(X_test, y_test, y_pred, h=64, w=64, n_row=4, n_col=6):
    """Visualise les prédictions du modèle."""
    def title(y_pred, y_test, target_names, i):
        pred_name = target_names[y_pred[i]]
        true_name = target_names[y_test[i]]
        return f'Prédit: {pred_name}\nVrai: {true_name}'
    
    target_names = [str(i) for i in range(40)]
    prediction_titles = [title(y_pred, y_test, target_names, i)
                         for i in range(y_pred.shape[0])]
    
    plot_gallery(X_test, prediction_titles, h, w, n_row, n_col)
    plt.suptitle("Prédictions du modèle SVM", fontsize=16)
    plt.show()


def visualize_eigenfaces(pca, h=64, w=64, n_row=4, n_col=7):
    """Visualise les eigenfaces (composantes principales)."""
    eigenfaces = pca.components_.reshape((pca.n_components_, h, w))
    eigenface_titles = [f"Eigenface {i}" for i in range(eigenfaces.shape[0])]
    
    plot_gallery(eigenfaces, eigenface_titles, h, w, n_row, n_col)
    plt.suptitle("Les premières eigenfaces", fontsize=16)
    plt.show()


def optimize_hyperparameters(X, y, n_components=150):
    """Optimise les hyperparamètres du modèle SVM."""
    # Division des données en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42)
    
    # Réduction de dimension avec PCA
    pca = PCA(n_components=n_components, whiten=True)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    # Définition des paramètres à tester
    param_grid = {
        'C': [1, 10, 100, 1000],
        'gamma': [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.1],
        'kernel': ['rbf', 'poly']
    }
    
    print("Optimisation des hyperparamètres...")
    t0 = time.time()
    
    # Création du modèle GridSearchCV
    grid_search = GridSearchCV(svm.SVC(), param_grid, cv=3, n_jobs=-1, verbose=2)
    
    # Entraînement du modèle
    grid_search.fit(X_train_pca, y_train)
    
    print(f"Fait en {time.time() - t0:.3f}s")
    
    # Affichage des meilleurs paramètres
    print(f"Meilleurs paramètres: {grid_search.best_params_}")
    print(f"Meilleur score: {grid_search.best_score_:.4f}")
    
    # Évaluation du meilleur modèle sur l'ensemble de test
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test_pca)
    accuracy = metrics.accuracy_score(y_test, y_pred)
    print(f"Précision du meilleur modèle sur l'ensemble de test: {accuracy:.4f}")
    
    return best_model, pca, X_train, X_test, y_train, y_test, y_pred, accuracy


def analyze_errors(X_test, y_test, y_pred, h=64, w=64):
    """Analyse les erreurs de classification."""
    # Identification des erreurs
    error_indices = np.where(y_test != y_pred)[0]
    
    if len(error_indices) == 0:
        print("Aucune erreur de classification !")
        return
    
    print(f"Nombre d'erreurs: {len(error_indices)} sur {len(y_test)} exemples de test")
    
    # Visualisation des erreurs
    error_titles = [f"Prédit: {y_pred[i]}\nVrai: {y_test[i]}" for i in error_indices]
    
    plot_gallery([X_test[i] for i in error_indices], error_titles, h, w)
    plt.suptitle("Exemples mal classifiés", fontsize=16)
    plt.show()


def run_face_classification():
    """Exécute l'ensemble du processus de classification de visages."""
    print("Chargement des données...")
    X, y, faces = load_face_data()
    
    print("\nVisualisation de quelques exemples...")
    visualize_faces(X, y)
    
    print("\nEntraînement du classifieur SVM...")
    clf, pca, X_train, X_test, y_train, y_test, y_pred, accuracy, cm = train_face_classifier(X, y)
    
    print("\nVisualisation des prédictions...")
    visualize_predictions(X_test, y_test, y_pred)
    
    print("\nVisualisation des eigenfaces...")
    visualize_eigenfaces(pca)
    
    print("\nAnalyse des erreurs...")
    analyze_errors(X_test, y_test, y_pred)
    
    print("\nOptimisation des hyperparamètres...")
    best_model, pca_opt, X_train_opt, X_test_opt, y_train_opt, y_test_opt, y_pred_opt, accuracy_opt = optimize_hyperparameters(X, y)
    
    print("\nVisualisation des prédictions avec le modèle optimisé...")
    visualize_predictions(X_test_opt, y_test_opt, y_pred_opt)
    
    print("\nAnalyse des erreurs avec le modèle optimisé...")
    analyze_errors(X_test_opt, y_test_opt, y_pred_opt)
    
    return best_model, pca_opt, accuracy_opt


if __name__ == "__main__":
    print("Classification de visages avec SVM")
    print("=================================")
    
    best_model, pca, accuracy = run_face_classification()
    
    print(f"\nPrécision finale: {accuracy:.4f}")