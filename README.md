# TP Support Vector Machines (SVM)

Ce projet contient l'implémentation et l'exploration des Support Vector Machines (SVM) à travers différentes applications et aspects théoriques.

## Structure du projet

- `tp.ipynb` : Notebook Jupyter principal contenant l'ensemble des exercices et explications
- `requirements.txt` : Liste des dépendances Python nécessaires
- `gui_exploration.py` : Module d'exploration interactive des SVM avec interface graphique
- `face_classification.py` : Module de classification de visages avec SVM
- `primal_dual_link.py` : Module démontrant le lien entre les formulations primale et duale des SVM
- `rapport_svm.tex` : Document LaTeX pour la documentation des résultats

## Prérequis

Pour exécuter ce projet, vous aurez besoin de Python 3.6+ et des bibliothèques suivantes :

```
numpy>=1.20.0
scipy>=1.6.0
scikit-learn>=0.24.0
matplotlib>=3.3.0
pandas>=1.2.0
jupyter>=1.0.0
seaborn>=0.11.0
```

Vous pouvez installer ces dépendances avec la commande :

```bash
pip install -r requirements.txt
```

## Contenu du TP

Ce TP explore les SVM à travers les aspects suivants :

1. **Théorie des SVM**
   - Principe de base
   - Formulation primale et duale
   - Fonction de perte Hinge
   - Noyaux (kernels)

2. **Classification avec le dataset Iris**
   - Implémentation de SVM avec différents noyaux (linéaire, polynomial, RBF)
   - Visualisation des frontières de décision
   - Optimisation des hyperparamètres

3. **Classification de visages**
   - Utilisation du dataset Olivetti faces
   - Réduction de dimension avec PCA
   - Classification avec SVM
   - Analyse des erreurs

4. **Module d'exploration interactive**
   - Interface graphique pour explorer l'impact des hyperparamètres
   - Visualisation en temps réel des frontières de décision
   - Génération de différents types de données synthétiques

5. **Lien entre formulation primale et duale**
   - Implémentation des deux formulations
   - Démonstration du lien théorique
   - Visualisation des résultats

## Utilisation

### Notebook principal

Pour exécuter le notebook principal :

```bash
jupyter notebook tp.ipynb
```

### Module d'exploration interactive

Pour lancer l'interface graphique d'exploration :

```bash
python gui_exploration.py
```

### Classification de visages

Pour exécuter le module de classification de visages :

```bash
python face_classification.py
```

### Lien primal-dual

Pour exécuter la démonstration du lien entre formulations primale et duale :

```bash
python primal_dual_link.py
```

### Génération du rapport LaTeX

Pour générer le rapport PDF à partir du fichier LaTeX :

```bash
pdflatex rapport_svm.tex
```

## Résultats attendus

- Compréhension approfondie des SVM et de leurs applications
- Maîtrise des différents types de noyaux et de leur impact
- Capacité à optimiser les hyperparamètres des SVM
- Connaissance des aspects théoriques (formulation primale/duale, fonction de perte)
- Expérience pratique avec des problèmes de classification réels

## Références

1. Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine learning, 20(3), 273-297.
2. Schölkopf, B., & Smola, A. J. (2002). Learning with kernels: support vector machines, regularization, optimization, and beyond. MIT press.
3. Scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, pp. 2825-2830, 2011.