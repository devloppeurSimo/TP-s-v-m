import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets, svm
from matplotlib.colors import ListedColormap
import tkinter as tk
from tkinter import ttk, Frame, Label, Scale, OptionMenu, StringVar, IntVar, DoubleVar
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class SVMExplorer:
    def __init__(self, root):
        self.root = root
        self.root.title("Explorateur de SVM")
        self.root.geometry("1000x800")
        
        # Paramètres par défaut
        self.kernel_var = StringVar(value="rbf")
        self.C_var = DoubleVar(value=1.0)
        self.gamma_var = DoubleVar(value=0.7)
        self.degree_var = IntVar(value=3)
        self.noise_var = DoubleVar(value=0.1)
        self.n_samples_var = IntVar(value=100)
        self.dataset_var = StringVar(value="moons")
        
        # Création de l'interface
        self.create_widgets()
        
        # Génération initiale des données et affichage
        self.update_plot()
    
    def create_widgets(self):
        # Frame principale
        main_frame = Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Frame pour les contrôles
        control_frame = Frame(main_frame, borderwidth=2, relief="ridge")
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        # Frame pour le graphique
        self.plot_frame = Frame(main_frame)
        self.plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Contrôles pour le dataset
        dataset_frame = Frame(control_frame, borderwidth=2, relief="groove")
        dataset_frame.pack(fill=tk.X, padx=5, pady=5)
        
        Label(dataset_frame, text="Dataset", font=("Arial", 12, "bold")).pack(anchor="w")
        
        dataset_options = ["moons", "circles", "blobs", "classification"]
        dataset_menu = OptionMenu(dataset_frame, self.dataset_var, *dataset_options)
        dataset_menu.pack(fill=tk.X, padx=5, pady=5)
        
        Label(dataset_frame, text="Nombre d'échantillons").pack(anchor="w")
        n_samples_scale = Scale(dataset_frame, from_=50, to=500, orient=tk.HORIZONTAL,
                               variable=self.n_samples_var, resolution=10)
        n_samples_scale.pack(fill=tk.X, padx=5, pady=5)
        
        Label(dataset_frame, text="Niveau de bruit").pack(anchor="w")
        noise_scale = Scale(dataset_frame, from_=0.0, to=0.5, orient=tk.HORIZONTAL,
                           variable=self.noise_var, resolution=0.05)
        noise_scale.pack(fill=tk.X, padx=5, pady=5)
        
        # Contrôles pour le modèle SVM
        svm_frame = Frame(control_frame, borderwidth=2, relief="groove")
        svm_frame.pack(fill=tk.X, padx=5, pady=5)
        
        Label(svm_frame, text="Paramètres SVM", font=("Arial", 12, "bold")).pack(anchor="w")
        
        Label(svm_frame, text="Type de noyau").pack(anchor="w")
        kernel_options = ["linear", "poly", "rbf", "sigmoid"]
        kernel_menu = OptionMenu(svm_frame, self.kernel_var, *kernel_options)
        kernel_menu.pack(fill=tk.X, padx=5, pady=5)
        
        Label(svm_frame, text="Paramètre C (régularisation)").pack(anchor="w")
        C_scale = Scale(svm_frame, from_=0.1, to=10.0, orient=tk.HORIZONTAL,
                       variable=self.C_var, resolution=0.1)
        C_scale.pack(fill=tk.X, padx=5, pady=5)
        
        Label(svm_frame, text="Paramètre gamma").pack(anchor="w")
        gamma_scale = Scale(svm_frame, from_=0.1, to=2.0, orient=tk.HORIZONTAL,
                           variable=self.gamma_var, resolution=0.1)
        gamma_scale.pack(fill=tk.X, padx=5, pady=5)
        
        Label(svm_frame, text="Degré (pour noyau polynomial)").pack(anchor="w")
        degree_scale = Scale(svm_frame, from_=1, to=5, orient=tk.HORIZONTAL,
                            variable=self.degree_var, resolution=1)
        degree_scale.pack(fill=tk.X, padx=5, pady=5)
        
        # Bouton pour mettre à jour le graphique
        update_button = ttk.Button(control_frame, text="Mettre à jour", command=self.update_plot)
        update_button.pack(fill=tk.X, padx=5, pady=10)
        
        # Frame pour les informations
        self.info_frame = Frame(control_frame, borderwidth=2, relief="groove")
        self.info_frame.pack(fill=tk.X, padx=5, pady=5)
        
        Label(self.info_frame, text="Informations", font=("Arial", 12, "bold")).pack(anchor="w")
        
        self.n_support_label = Label(self.info_frame, text="Vecteurs de support: 0")
        self.n_support_label.pack(anchor="w", padx=5, pady=2)
        
        self.accuracy_label = Label(self.info_frame, text="Précision: 0.00")
        self.accuracy_label.pack(anchor="w", padx=5, pady=2)
        
        # Création de la figure matplotlib
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def generate_data(self):
        n_samples = self.n_samples_var.get()
        noise = self.noise_var.get()
        dataset_type = self.dataset_var.get()
        
        if dataset_type == "moons":
            X, y = datasets.make_moons(n_samples=n_samples, noise=noise, random_state=42)
        elif dataset_type == "circles":
            X, y = datasets.make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=42)
        elif dataset_type == "blobs":
            X, y = datasets.make_blobs(n_samples=n_samples, centers=2, random_state=42)
        elif dataset_type == "classification":
            X, y = datasets.make_classification(n_samples=n_samples, n_features=2, n_redundant=0, 
                                              n_informative=2, random_state=42, n_clusters_per_class=1)
        
        return X, y
    
    def update_plot(self):
        # Récupération des paramètres
        kernel = self.kernel_var.get()
        C = self.C_var.get()
        gamma = self.gamma_var.get()
        degree = self.degree_var.get()
        
        # Génération des données
        X, y = self.generate_data()
        
        # Création et entraînement du modèle SVM
        if kernel == "poly":
            model = svm.SVC(kernel=kernel, C=C, gamma=gamma, degree=degree)
        else:
            model = svm.SVC(kernel=kernel, C=C, gamma=gamma)
        
        model.fit(X, y)
        
        # Mise à jour des informations
        n_support_vectors = model.support_vectors_.shape[0]
        accuracy = model.score(X, y)
        
        self.n_support_label.config(text=f"Vecteurs de support: {n_support_vectors}")
        self.accuracy_label.config(text=f"Précision: {accuracy:.4f}")
        
        # Visualisation
        self.ax.clear()
        
        # Définir la grille
        h = 0.02
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
        
        # Prédire sur la grille
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # Tracer la frontière de décision
        cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA'])
        cmap_bold = ListedColormap(['#FF0000', '#00FF00'])
        
        self.ax.contourf(xx, yy, Z, alpha=0.3, cmap=cmap_light)
        
        # Tracer les points
        self.ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolors='k')
        
        # Tracer les vecteurs de support
        self.ax.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], s=100,
                    facecolors='none', edgecolors='k', linewidths=2)
        
        self.ax.set_xlim(xx.min(), xx.max())
        self.ax.set_ylim(yy.min(), yy.max())
        self.ax.set_title(f'SVM avec noyau {kernel}, C={C}, gamma={gamma}' + 
                      (f', degree={degree}' if kernel == 'poly' else ''))
        self.ax.set_xlabel('Caractéristique 1')
        self.ax.set_ylabel('Caractéristique 2')
        
        self.canvas.draw()

# Fonction pour lancer l'application
def run_app():
    root = tk.Tk()
    app = SVMExplorer(root)
    root.mainloop()

if __name__ == "__main__":
    run_app()