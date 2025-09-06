import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize


def generate_linearly_separable_data(n_samples=100, random_state=42):
    """Génère des données linéairement séparables pour démontrer le lien primal-dual."""
    np.random.seed(random_state)
    
    # Générer deux clusters bien séparés
    X_positive = np.random.randn(n_samples // 2, 2) * 0.5 + np.array([2, 2])
    X_negative = np.random.randn(n_samples // 2, 2) * 0.5 + np.array([-2, -2])
    
    X = np.vstack([X_positive, X_negative])
    y = np.hstack([np.ones(n_samples // 2), -np.ones(n_samples // 2)])
    
    # Mélanger les données
    indices = np.random.permutation(n_samples)
    X, y = X[indices], y[indices]
    
    return X, y


def primal_svm(X, y, C=1.0):
    """Implémentation de la formulation primale du SVM."""
    n_samples, n_features = X.shape
    
    # Fonction objectif à minimiser: (1/2) * ||w||^2 + C * sum(xi)
    def objective(params):
        w = params[:n_features]
        b = params[n_features]
        xi = params[n_features+1:]
        
        # Terme de régularisation
        reg_term = 0.5 * np.sum(w**2)
        
        # Terme de pénalité
        penalty_term = C * np.sum(xi)
        
        return reg_term + penalty_term
    
    # Contraintes: y_i * (w^T * x_i + b) >= 1 - xi_i, xi_i >= 0
    constraints = []
    
    # Contrainte y_i * (w^T * x_i + b) >= 1 - xi_i
    for i in range(n_samples):
        def constraint_margin(params, i=i):
            w = params[:n_features]
            b = params[n_features]
            xi = params[n_features+1:]
            return y[i] * (np.dot(w, X[i]) + b) - 1 + xi[i]
        
        constraints.append({'type': 'ineq', 'fun': constraint_margin})
    
    # Contrainte xi_i >= 0
    for i in range(n_samples):
        def constraint_xi(params, i=i):
            xi = params[n_features+1:]
            return xi[i]
        
        constraints.append({'type': 'ineq', 'fun': constraint_xi})
    
    # Point initial
    initial_params = np.zeros(n_features + 1 + n_samples)
    
    # Résolution du problème d'optimisation
    result = minimize(objective, initial_params, constraints=constraints, method='SLSQP')
    
    # Extraction des paramètres optimaux
    w_primal = result.x[:n_features]
    b_primal = result.x[n_features]
    xi_primal = result.x[n_features+1:]
    
    return w_primal, b_primal, xi_primal


def dual_svm(X, y, C=1.0):
    """Implémentation de la formulation duale du SVM."""
    n_samples = X.shape[0]
    
    # Calcul de la matrice de Gram
    K = np.dot(X, X.T)
    
    # Fonction objectif à maximiser: sum(alpha_i) - (1/2) * sum(alpha_i * alpha_j * y_i * y_j * K(x_i, x_j))
    # Comme minimize minimise, on inverse le signe
    def objective(alpha):
        return -np.sum(alpha) + 0.5 * np.sum(np.outer(alpha * y, alpha * y) * K)
    
    # Contrainte: sum(alpha_i * y_i) = 0
    def constraint_sum(alpha):
        return np.abs(np.sum(alpha * y))
    
    constraints = [{'type': 'eq', 'fun': constraint_sum}]
    
    # Bornes: 0 <= alpha_i <= C
    bounds = [(0, C) for _ in range(n_samples)]
    
    # Point initial
    initial_alpha = np.zeros(n_samples)
    
    # Résolution du problème d'optimisation
    result = minimize(objective, initial_alpha, constraints=constraints, bounds=bounds, method='SLSQP')
    
    # Extraction des multiplicateurs de Lagrange optimaux
    alpha_dual = result.x
    
    # Calcul de w à partir des alpha
    w_dual = np.sum(alpha_dual.reshape(-1, 1) * y.reshape(-1, 1) * X, axis=0)
    
    # Calcul de b à partir des vecteurs de support
    support_indices = np.where((alpha_dual > 1e-5) & (alpha_dual < C - 1e-5))[0]
    if len(support_indices) > 0:
        b_dual = np.mean(y[support_indices] - np.dot(X[support_indices], w_dual))
    else:
        # Fallback si aucun vecteur de support n'est trouvé
        margin_indices = np.where(alpha_dual > 1e-5)[0]
        if len(margin_indices) > 0:
            b_dual = np.mean(y[margin_indices] - np.dot(X[margin_indices], w_dual))
        else:
            b_dual = 0
    
    return w_dual, b_dual, alpha_dual


def demonstrate_primal_dual_link():
    """Démontre le lien entre les formulations primale et duale des SVM."""
    # Génération des données
    X, y = generate_linearly_separable_data(n_samples=100)
    
    # Standardisation des données
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Résolution des problèmes primal et dual
    w_primal, b_primal, xi_primal = primal_svm(X_scaled, y, C=1.0)
    w_dual, b_dual, alpha_dual = dual_svm(X_scaled, y, C=1.0)
    
    # Affichage des résultats
    print("Formulation primale:")
    print(f"w = {w_primal}")
    print(f"b = {b_primal}")
    print(f"||w|| = {np.linalg.norm(w_primal)}")
    
    print("\nFormulation duale:")
    print(f"w = {w_dual}")
    print(f"b = {b_dual}")
    print(f"||w|| = {np.linalg.norm(w_dual)}")
    
    print("\nComparaison:")
    print(f"Différence ||w_primal - w_dual|| = {np.linalg.norm(w_primal - w_dual)}")
    print(f"Différence |b_primal - b_dual| = {np.abs(b_primal - b_dual)}")
    
    # Visualisation
    plt.figure(figsize=(12, 5))
    
    # Tracé des données
    plt.subplot(1, 2, 1)
    plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    
    # Tracé des hyperplans
    x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
    y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
    
    # Hyperplan primal
    Z_primal = np.dot(np.c_[xx.ravel(), yy.ravel()], w_primal) + b_primal
    Z_primal = Z_primal.reshape(xx.shape)
    plt.contour(xx, yy, Z_primal, levels=[0], colors='blue', linestyles='-', linewidths=2)
    plt.contour(xx, yy, Z_primal, levels=[-1, 1], colors='blue', linestyles='--', linewidths=1)
    
    # Hyperplan dual
    Z_dual = np.dot(np.c_[xx.ravel(), yy.ravel()], w_dual) + b_dual
    Z_dual = Z_dual.reshape(xx.shape)
    plt.contour(xx, yy, Z_dual, levels=[0], colors='red', linestyles='-', linewidths=2)
    plt.contour(xx, yy, Z_dual, levels=[-1, 1], colors='red', linestyles='--', linewidths=1)
    
    plt.title('Comparaison des hyperplans primal (bleu) et dual (rouge)')
    plt.xlabel('Caractéristique 1')
    plt.ylabel('Caractéristique 2')
    
    # Tracé des multiplicateurs de Lagrange
    plt.subplot(1, 2, 2)
    plt.bar(range(len(alpha_dual)), alpha_dual)
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.title('Multiplicateurs de Lagrange (alpha)')
    plt.xlabel('Indice de l\'exemple')
    plt.ylabel('Valeur de alpha')
    
    plt.tight_layout()
    plt.show()
    
    # Identification des vecteurs de support
    support_indices = np.where(alpha_dual > 1e-5)[0]
    print(f"\nNombre de vecteurs de support: {len(support_indices)}")
    
    # Visualisation des vecteurs de support
    plt.figure(figsize=(8, 6))
    plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k', alpha=0.5)
    plt.scatter(X_scaled[support_indices, 0], X_scaled[support_indices, 1], s=100, facecolors='none', edgecolors='k', linewidths=2)
    
    # Hyperplan dual
    plt.contour(xx, yy, Z_dual, levels=[0], colors='red', linestyles='-', linewidths=2)
    plt.contour(xx, yy, Z_dual, levels=[-1, 1], colors='red', linestyles='--', linewidths=1)
    
    plt.title('Vecteurs de support (cercles noirs)')
    plt.xlabel('Caractéristique 1')
    plt.ylabel('Caractéristique 2')
    plt.tight_layout()
    plt.show()


def demonstrate_with_iris():
    """Démontre le lien primal-dual sur le dataset Iris."""
    # Chargement du dataset Iris
    iris = datasets.load_iris()
    X = iris.data[:, :2]  # On utilise seulement les deux premières caractéristiques pour la visualisation
    y = iris.target
    
    # On se concentre sur deux classes pour la classification binaire
    X = X[y != 2]
    y = y[y != 2]
    y = 2 * y - 1  # Convertir en {-1, 1}
    
    # Standardisation des données
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Résolution des problèmes primal et dual
    w_primal, b_primal, xi_primal = primal_svm(X_scaled, y, C=1.0)
    w_dual, b_dual, alpha_dual = dual_svm(X_scaled, y, C=1.0)
    
    # Affichage des résultats
    print("Dataset Iris - Formulation primale:")
    print(f"w = {w_primal}")
    print(f"b = {b_primal}")
    print(f"||w|| = {np.linalg.norm(w_primal)}")
    
    print("\nDataset Iris - Formulation duale:")
    print(f"w = {w_dual}")
    print(f"b = {b_dual}")
    print(f"||w|| = {np.linalg.norm(w_dual)}")
    
    # Visualisation
    plt.figure(figsize=(12, 5))
    
    # Tracé des données
    plt.subplot(1, 2, 1)
    plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    
    # Tracé des hyperplans
    x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
    y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
    
    # Hyperplan primal
    Z_primal = np.dot(np.c_[xx.ravel(), yy.ravel()], w_primal) + b_primal
    Z_primal = Z_primal.reshape(xx.shape)
    plt.contour(xx, yy, Z_primal, levels=[0], colors='blue', linestyles='-', linewidths=2)
    plt.contour(xx, yy, Z_primal, levels=[-1, 1], colors='blue', linestyles='--', linewidths=1)
    
    # Hyperplan dual
    Z_dual = np.dot(np.c_[xx.ravel(), yy.ravel()], w_dual) + b_dual
    Z_dual = Z_dual.reshape(xx.shape)
    plt.contour(xx, yy, Z_dual, levels=[0], colors='red', linestyles='-', linewidths=2)
    plt.contour(xx, yy, Z_dual, levels=[-1, 1], colors='red', linestyles='--', linewidths=1)
    
    plt.title('Iris: Comparaison des hyperplans primal (bleu) et dual (rouge)')
    plt.xlabel('Longueur des sépales (normalisée)')
    plt.ylabel('Largeur des sépales (normalisée)')
    
    # Tracé des multiplicateurs de Lagrange
    plt.subplot(1, 2, 2)
    plt.bar(range(len(alpha_dual)), alpha_dual)
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.title('Iris: Multiplicateurs de Lagrange (alpha)')
    plt.xlabel('Indice de l\'exemple')
    plt.ylabel('Valeur de alpha')
    
    plt.tight_layout()
    plt.show()
    
    # Identification des vecteurs de support
    support_indices = np.where(alpha_dual > 1e-5)[0]
    print(f"\nNombre de vecteurs de support: {len(support_indices)}")


if __name__ == "__main__":
    print("Démonstration du lien entre formulations primale et duale des SVM")
    print("=================================================================\n")
    
    print("1. Démonstration sur des données synthétiques linéairement séparables")
    demonstrate_primal_dual_link()
    
    print("\n2. Démonstration sur le dataset Iris")
    demonstrate_with_iris()