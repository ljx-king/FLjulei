import os
# 设置Hugging Face镜像源为百川智能镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel
import matplotlib.pyplot as plt

# 指定模型和分词器的下载路径
cache_dir = './models_cache'  # 这里可以修改为你想要的路径
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir)

# 加载BERT模型和分词器
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased', cache_dir=cache_dir)
model = AutoModel.from_pretrained('bert-base-uncased', cache_dir=cache_dir)

# CIFAR-10的标签名称
cifar10_classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# 为每个标签定义对应的句子解释
cifar10_explanations = (
    'A flying vehicle with wings and engines used for transportation in the air',
    'A four-wheeled motor vehicle used for transportation on roads',
    'A warm-blooded egg-laying vertebrate with feathers and wings',
    'A small domesticated carnivorous mammal with soft fur and a long tail',
    'A large wild mammal with antlers and long legs found in forests',
    'A domesticated carnivorous mammal often kept as a pet',
    'A small amphibian with smooth skin that lives both on land and in water',
    'A large, hoofed mammal often used for riding and work',
    'A large watercraft used for transportation on seas and oceans',
    'A large motor vehicle used for transporting goods on roads'
)

# 将所有的标签解释转化为对应的语义向量
label_vectors = []
for explanation in cifar10_explanations:
    inputs = tokenizer(explanation, return_tensors='pt')
    outputs = model(**inputs)
    # 使用[CLS]标记的输出作为句子的表示
    label_vector = outputs.last_hidden_state[:, 0, :].detach().numpy().flatten()
    label_vectors.append(label_vector)

# 将标签向量转换为numpy数组
label_vectors = np.array(label_vectors)

# 计算标签向量之间的相似度矩阵
similarity_matrix = cosine_similarity(label_vectors)

# 客户端数量
num_clients = similarity_matrix.shape[0]

# 生成客户端 ID 列表
client_ids = list(range(num_clients))

# 打印相似度矩阵
print("相似度矩阵：")
print(similarity_matrix)

# 可视化相似度矩阵
plt.imshow(similarity_matrix, cmap='hot', interpolation='nearest')
plt.colorbar()
plt.title('Similarity Matrix')
plt.xlabel('Client Index')
plt.ylabel('Client Index')

# 设置横纵轴的刻度为客户端 ID
plt.xticks(np.arange(num_clients), client_ids)
plt.yticks(np.arange(num_clients), client_ids)

plt.show()