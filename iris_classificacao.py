# iris_classificacao.py
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# Carregando o dataset
iris = load_iris()

# Convertendo para DataFrame (só pra visualizar melhor)
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
df['flower_name'] = df['target'].apply(lambda x: iris.target_names[x])

print("Visualizando os primeiros dados:\n", df.head())

# Separando variáveis (entradas e saídas)
X = iris.data
y = iris.target

# Dividindo entre treino (70%) e teste (30%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Criando o modelo KNN (K-Nearest Neighbors)
modelo = KNeighborsClassifier(n_neighbors=3)
modelo.fit(X_train, y_train)

# Fazendo previsões
y_pred = modelo.predict(X_test)

# Avaliando o modelo
print("\nAcurácia:", accuracy_score(y_test, y_pred))
print("\nRelatório de classificação:\n", classification_report(y_test, y_pred, target_names=iris.target_names))

# Exemplo de previsão manual
exemplo = [[5.0, 3.4, 1.5, 0.2]]  # valores de sépala/pétala
pred = modelo.predict(exemplo)
print(f"\nA flor com medidas {exemplo} é da espécie: {iris.target_names[pred[0]]}")
