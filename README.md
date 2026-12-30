# Red Neuronal desde Cero (MNIST con NumPy)

Implementación educativa de una red neuronal artificial construida desde cero utilizando únicamente **álgebra lineal con NumPy**, sin frameworks de aprendizaje profundo como TensorFlow o PyTorch. El modelo aprende a clasificar dígitos escritos a mano del `0` al `9` a partir de imágenes en escala de grises de `28 × 28` píxeles (`784` entradas), normalizadas al rango `[0, 1]`.

La arquitectura consta de tres capas: entrada (`784` nodos), una capa oculta (`10` neuronas) y una capa de salida (`10` neuronas). Basado en el notebook de *Samson Zhang (wwsalmon)*.

![Arquitectura de la red neuronal](img/arquitectura.png)

## Fórmulas utilizadas

### 1. Propagación hacia adelante (*Forward Propagation*)
$$Z^{[1]} = W^{[1]}X + b^{[1]}, \qquad A^{[1]} = \text{ReLU}(Z^{[1]}) = \max(0, Z^{[1]})$$
$$Z^{[2]} = W^{[2]}A^{[1]} + b^{[2]}, \qquad A^{[2]} = \text{softmax}(Z^{[2]}) = \frac{e^{Z^{[2]}}}{\sum e^{Z^{[2]}}}$$

### 2. Propagación hacia atrás (*Backward Propagation*)
$$dZ^{[2]} = A^{[2]} - Y_{\text{one-hot}}$$
$$dW^{[2]} = \frac{1}{m} dZ^{[2]} A^{[1]T}, \qquad db^{[2]} = \frac{1}{m} \sum dZ^{[2]}$$
$$dZ^{[1]} = W^{[2]T} dZ^{[2]} * \text{ReLU}'(Z^{[1]})$$
$$dW^{[1]} = \frac{1}{m} dZ^{[1]} X^T, \qquad db^{[1]} = \frac{1}{m} \sum dZ^{[1]}$$

### 3. Actualización de parámetros (*Gradient Descent*)
$$W := W - \alpha \, dW, \qquad b := b - \alpha \, db$$

## Estructura
- `nn.py`: carga y preprocesamiento de `datos/train.csv`, entrenamiento por descenso de gradiente y visualización de predicciones con `matplotlib`.
