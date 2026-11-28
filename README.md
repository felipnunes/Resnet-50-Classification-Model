<div align="center">

# 🦋 ResNet-50: classificação de insetos com dados sintéticos

**Primeiro experimento de classificação da minha Iniciação Científica na UFABC: uma ResNet-50 treinada só com imagens sintéticas de insetos e testada em fotos reais.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-ResNet--50-EE4C2C)
![IC](https://img.shields.io/badge/Inicia%C3%A7%C3%A3o_Cient%C3%ADfica-UFABC_2023-006633)

</div>

---

## 📌 Sobre

Montar um dataset de fotos de insetos é caro: cada espécime precisa ser coletado, preparado, fotografado e rotulado. A proposta da minha Iniciação Científica é substituir boa parte desse trabalho por **imagens sintéticas**. Modelos 3D dos insetos são renderizados em cenas aleatórias (*domain randomization*), e um classificador aprende com essas imagens para depois reconhecer insetos em fotos reais.

As imagens sintéticas vieram do **[ABC Dataset](https://github.com/felipnunes/abcdataset)**, o gerador que desenvolvi em Unity, na versão de 2023. Este repositório é a outra ponta do pipeline: **o classificador**. Ele treina uma ResNet-50 com as imagens geradas e mede quanto ela acerta em **fotos reais que nunca viu**.

```mermaid
flowchart LR
    A["Modelos 3D<br/>de insetos"] --> B["ABC Dataset<br/>(Unity)"]
    B --> C["Imagens sintéticas<br/>(estilo sketch)"]
    C --> D["ResNet-50<br/>pré-treinada na ImageNet"]
    D --> E["Fine-tuning<br/>test.py"]
    E --> F["Pesos .pth"]
    F --> G["Teste em fotos reais<br/>testeDeModelo.py"]
```

## ⚙️ Como funciona

### Treino: [`test.py`](test.py)

- **Dataset próprio** (`CustomImageDataset`): lê as imagens de uma pasta por classe e usa o nome da pasta como rótulo.
- **Pré-processamento:** redimensiona para 224 × 224 e normaliza com a média e o desvio padrão da ImageNet.
- **Divisão:** 75% treino e 25% teste, aleatória.
- **Modelo:** ResNet-50 com pesos da ImageNet (*transfer learning*). A última camada (`fc`) é trocada por uma com o número de classes do dataset.
- **Treino:** 10 épocas, `CrossEntropyLoss`, SGD (lr = 0,001, momentum = 0,9), batch de 64 e barra de progresso com `tqdm`.
- **Saída:** acurácia no conjunto de teste sintético e os pesos salvos em `resnet50_custom_dataset.pth`.

### Teste em imagens reais: [`testeDeModelo.py`](testeDeModelo.py)

- Carrega os pesos treinados e roda o modelo numa pasta de **fotos reais**.
- A classe correta de cada foto vem do **primeiro caractere do nome do arquivo** (ex.: `2_foto.jpg` é da classe 2).
- Mostra a previsão para cada imagem e a **acurácia final** na generalização de sintético para real.

## 📦 Modelos treinados

| Arquivo | Classes | Descrição |
|---|:---:|---|
| `resnet50_4000_images.pth` | 4 | Treinado com 4.000 imagens sintéticas |
| `resnet50_Insetos_400_modelos.pth` | 5 | Versão treinada no dataset de insetos com 400 modelos |

Os dois arquivos guardam o `state_dict` de uma ResNet-50 com a camada `fc` ajustada ao número de classes.

## 🚀 Como usar

1. Instale as dependências:
   ```bash
   pip install torch torchvision tqdm
   ```
2. Organize as imagens de treino em **uma pasta por classe**:
   ```
   dataset/Sketch/
   ├── classe_a/  (imagens .png/.jpg)
   ├── classe_b/
   └── ...
   ```
3. Ajuste os caminhos no início dos scripts: eles apontam para pastas do meu computador. Depois, rode:
   ```bash
   python test.py           # treina e salva resnet50_custom_dataset.pth
   python testeDeModelo.py  # avalia em fotos reais
   ```
   No `testeDeModelo.py`, ajuste também `num_classes` para o modelo que estiver carregando (4 ou 5).

## 🔗 Projetos relacionados

- **[ABC Dataset](https://github.com/felipnunes/abcdataset)**: o gerador de datasets sintéticos que produziu as imagens de treino. Hoje ele usa 3D Gaussian Splatting e gera labels para detecção com YOLO.
- **[Artigo: Redes Neurais Convolucionais](https://github.com/felipnunes/Artigo-Redes-Neurais-Convolucionais)**: compara VGG-16 e ResNet-50 treinadas com dados sintéticos randomizados.

## 👤 Autor

**Felipe Carvalho**: Iniciação Científica, UFABC.

[LinkedIn](https://linkedin.com/in/)
