"""
The most atomic way to train and inference a GPT in pure, dependency-free Python.
This file is the complete algorithm.
Everything else is just efficiency.
@karpathy
"""

import os       # os.path.exists
import math     # math.log, math.exp
import random   # random.seed, random.choices, random.gauss, random.shuffle

# Let there be order among chaos
random.seed(42)

# Let there be an input dataset `docs`: list[str] of documents (e.g. a dataset of names)
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [l.strip() for l in open('input.txt').read().strip().split('\n') if l.strip()] # list[str] of documents
random.shuffle(docs)  # 所有元素随机打乱
print(f"num docs: {len(docs)}")

# 让有一个分词器将字符串转换为离散符号并反向转换
chars = ['<BOS>'] + sorted(set(''.join(docs))) # 字符级分词器，以BOS分隔符
vocab_size = len(chars)
stoi = { ch:i for i, ch in enumerate(chars) } # encoding: map string to integer
itos = { i:ch for i, ch in enumerate(chars) } # decoding: map integer to string
BOS = stoi['<BOS>']
print(f"vocab size: {vocab_size}")

# Let there be an Autograd to apply the chain rule recursively across a computation graph and so
# calculate the gradients of the loss with respect to model parameters. 让我们有一个Autograd，它可以递归地在计算图中应用链式法则，从而计算损失相对于模型参数的梯度。
class Value:
    """Stores a single scalar value and its gradient."""

    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op # the op that produced this node, for graphviz / debugging / etc

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')
        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), 'log')
        def _backward():
            self.grad += (1 / self.data) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), 'exp')
        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        # topological order all of the children in the graph
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1
    def __repr__(self): return f"Value(data={self.data}, grad={self.grad})"

# Initialize the parameters, to store the knowledge of the model.
n_embd = 16     # embedding dimension
n_head = 4      # number of attention heads
n_layer = 1     # number of layers
block_size = 8  # maximum sequence length
head_dim = n_embd // n_head # dimension of each head
matrix = lambda nout, nin, std=0.02: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]  # 创建了一个可以生成随机矩阵的函数，名字叫 matrix。用于创建一个二维矩阵，矩阵中的每个元素都是一个 Value 对象，值从高斯分布（正态分布）随机采样。  等价于 def matrix(nout, nin, std=0.02)   random.gauss(0, std)从高斯分布（正态分布）中随机采样一个浮点数
state_dict = {'wte': matrix(vocab_size, n_embd), 'wpe': matrix(block_size, n_embd), 'lm_head': matrix(vocab_size, n_embd)} # 创建了一个字典（dictionary），用于存储模型的所有参数（权重）。 'wte'：Word Token Embeddings  'wpe'：Word Position Embeddings（位置嵌入）
# . 'wte'：Word Token Embeddings（词元嵌入）
# 'wte': matrix(vocab_size, n_embd)
# 含义：
# wte = Word Token Embeddings
# 将每个词（token）映射到高维向量空间
# 矩阵形状：
# vocab_size × n_embd
# 例如：50 × 16（50 个词，每个词 16 维）
# 作用：
# # 输入：token_id = 5# 输出：wte[5] → 一个 16 维向量 [0.01, -0.02, 0.03, ...]
# 每一行代表一个词的"语义向量"（通过训练学习）。

# 2. 'wpe'：Word Position Embeddings（位置嵌入）
# 'wpe': matrix(block_size, n_embd)
# 含义：
# wpe = Word Position Embeddings
# 将位置信息编码为向量（因为注意力机制本身没有位置感知）
# 矩阵形状：
# block_size × n_embd
# 例如：8 × 16（最多 8 个位置，每个位置 16 维）
# 作用：
# # 输入：pos_id = 3（第 4 个位置，从 0 开始）# 输出：wpe[3] → 一个 16 维向量 [0.005, 0.012, -0.007, ...]
# 告诉模型"这是序列中的第几个字符"。

# 3. 'lm_head'：Language Model Head（语言模型头）
# 'lm_head': matrix(vocab_size, n_embd)
# 含义：
# lm_head = Language Model Head
# 最后一层，将嵌入向量转换回词汇表上的概率分布
# 矩阵形状：
# vocab_size × n_embd
# 例如：50 × 16
# 作用：
# # 输入：16 维向量 x = [0.5, -0.3, 0.1, ...]# 输出：50 个 logits（每个词的得分）# 经过 softmax → 每个词的概率
# 预测"下一个词是什么"。

# 总结
# state_dict = {
# 'wte': 词嵌入矩阵,      # 字符 → 向量
# 'wpe': 位置嵌入矩阵,    # 位置 → 向量
# 'lm_head': 输出投影矩阵  # 向量 → 词概率
# }
# 这三个参数是 GPT 模型的基础组件，后续还会添加注意力层和 MLP 层的参数。

# 为每一层 Transformer 添加参数
# 注意力机制的 4 个权重矩阵
# MLP（前馈神经网络）的 2 个权重矩阵
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)  # 1. attn_wq：Query 投影矩阵， 作用：将输入向量投影到"查询空间"
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)  # attn_wk：Key 投影矩阵， 作用：将输入向量投影到"键空间"
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)  # attn_wv：Value 投影矩阵， 作用：将输入向量投影到"值空间"
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd, std=0)  # attn_wo：Output 投影矩阵（零初始化） 作用：注意力输出后的投影（残差连接前）
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)  # mlp_fc1：第一层全连接 作用：将 16 维扩展到 64 维（增加表达能力）
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd, std=0)  # mlp_fc2：第二层全连接（零初始化） 作用：将 64 维压缩回 16 维（残差连接前）

# state_dict.values():
#   ↓
# 矩阵1: [[v1, v2], [v3, v4]]
# 矩阵2: [[v5, v6], [v7, v8]]
#   ↓ 展平
# [v1, v2, v3, v4, v5, v6, v7, v8]
params = [p for mat in state_dict.values() for row in mat for p in row]  # 这是一个三层嵌套的列表推导式，将所有参数展平成一维列表。 into a single list[Value]
print(f"num params: {len(params)}")

# Define the model architecture: a stateless function mapping token sequence and parameters to logits over what comes next.
# Follow GPT-2, blessed among the GPTs, with minor differences: layernorm -> rmsnorm, no biases, GeLU -> ReLU^2

# 简单的线性变换函数，将输入向量 x 通过权重矩阵 w 映射到输出向量。
# 使用： Q、K、V 投影，注意力输出投影，MLP第一层、 MLP 第二层，语言模型头投影（存疑
# 输入 → 输出 向量 → 向量
# 核心操作：矩阵乘法 y = Wx
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


# 概率归一化，将任意实数向量转换为概率分布（所有元素和为 1，且都在 [0, 1] 之间）。
# 使用： 将注意力得分转换为概率权重
# 输入 → 输出 任意实数 → [0,1]概率
# 核心操作：exp(x) / Σexp(x)
def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]


# 均方根归一化（RMSNorm），对输入向量进行归一化处理，稳定训练过程。
# 使用 ：在 Transformer 每个子层前使用、输入归一化、注意力前归一化、MLP 前归一化
# 输入 → 输出： 向量 → 归一化向量
# 核心操作：x / √(mean(x²))
def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

# 以上三个函数是神经网络的基础组件 组合起来实现复杂的 transformer 架构


# gpt 函数是整个 GPT 模型的前向传播（forward pass），作用是：
# 输入：一个 token 和它的位置
# 输出：预测下一个 token 的概率分布（logits


# 参数说明
# 参数	类型	含义
# token_id	int	当前字符的 ID（词汇表索引）
# pos_id	int	当前字符在序列中的位置（0-7）
# keys	list	存储所有历史 Key 向量（用于注意力）
# values	list	存储所有历史 Value 向量（用于注意力）

# 返回值 logits：长度为 vocab_size 的向量，表示每个 token 的得分（未归一化的概率）
def gpt(token_id, pos_id, keys, values):
    # 阶段 1：输入嵌入（Embedding）
    tok_emb = state_dict['wte'][token_id] # token embedding
    pos_emb = state_dict['wpe'][pos_id] # position embedding
    x = [t + p for t, p in zip(tok_emb, pos_emb)] # joint token and position embedding
    x = rmsnorm(x)  # 归一化
    # 示例：
    # token_id = 5  # 字符 'e'
    # pos_id = 2  # 这是第3个字符
    #
    # tok_emb = [0.1, -0.2, 0.3, ...]  # 'e' 的语义向量
    # pos_emb = [0.05, 0.01, -0.03, ...]  # "位置2" 的向量
    # x = [0.15, -0.19, 0.27, ...]  # 融合后的表示

    # 阶段 2：Transformer 层处理
    # 循环 n_layer 次（本代码中只有 1 层），每层包含两个子模块：
    for li in range(n_layer):
        # 1) Multi-head attention block  子模块 A：多头自注意力（Multi-Head Self-Attention）

        # 保存残差
        x_residual = x
        x = rmsnorm(x)

        # 计算 Query, Key, Value
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])

        # 保存到历史（用于后续 token 注意）
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):   # 4个头并行处理
            hs = h * head_dim
            # 1. 提取当前头的 Q, K, V（每个头 4 维）
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]

            # 2. 计算注意力得分（Query 与所有 Key 的相似度）
            attn_logits = [sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5 for t in range(len(k_h))] # 点积

            # 3. Softmax 归一化为注意力权重
            attn_weights = softmax(attn_logits)

            # 4. 加权求和 Value
            head_out = [sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h))) for j in range(head_dim)]
            x_attn.extend(head_out)

        # 输出投影 + 残差连接：
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]

        # 2) MLP block 子模块 B：前馈神经网络（MLP）

        # 保存残差
        x_residual = x
        x = rmsnorm(x)

        # 两层全连接：扩展 → 激活 → 压缩
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = [xi.relu() ** 2 for xi in x]
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])

        # 残差连接
        x = [a + b for a, b in zip(x, x_residual)]

    # 阶段 3：输出层（Language Model Head） 最终的隐藏向量（16 维）映射到词汇表大小（例如 50 维），每个维度代表一个字符的得分。
    logits = linear(x, state_dict['lm_head'])  # 16维 → vocab_size 维
    return logits



# Let there be Adam, the blessed optimizer and its buffers
# 第一部分：Adam 优化器初始化
# Adam 优化器参数
# 参数	值	含义
# learning_rate	0.01	学习率，控制参数更新步长
# beta1	0.9	一阶动量衰减率（梯度的指数移动平均）
# beta2	0.95	二阶动量衰减率（梯度平方的指数移动平均）
# eps_adam	1e-8	防止除零的小常数
learning_rate, beta1, beta2, eps_adam = 1e-2, 0.9, 0.95, 1e-8


m = [0.0] * len(params) # first moment buffer
v = [0.0] * len(params) # second moment buffer

# Repeat in sequence
# 第二部分：训练循环（核心）
num_steps = 500 # number of training steps
for step in range(num_steps):

    # 步骤 1：数据准备
    # Take single document, tokenize it, surround it with BOS special token on both sides
    doc = docs[step % len(docs)] # 循环取文档（用模运算循环）
    tokens = [BOS] + [stoi[ch] for ch in doc] + [BOS] # 前后加 BOS 标记
    n = min(block_size, len(tokens) - 1) # 最多处理 block_size 个 token

#     doc = "alice"
#     tokens = [BOS, stoi['a'], stoi['l'], stoi['i'], stoi['c'], stoi['e'], BOS]
#            = [0, 1, 12, 9, 3, 5, 0]
#     n = min(8, 7 - 1) = 6  # 最多处理 6 个 token

    # 步骤 2：前向传播（计算损失）逐 token 处理：
    # Forward the token sequence through the model, building up the computation graph all the way to the loss.
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    losses = []
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits = gpt(token_id, pos_id, keys, values)
        probs = softmax(logits)
        loss_t = -probs[target_id].log()
        losses.append(loss_t)
    loss = (1 / n) * sum(losses) # final average loss over the document sequence. May yours be low.

    # 假设 tokens = [BOS, 'a', 'l', 'i', 'c', 'e', BOS]
    # pos_id=0: 输入 BOS,   预测 'a'  → 计算 loss_0
    # pos_id=1: 输入 'a',   预测 'l'  → 计算 loss_1
    # pos_id=2: 输入 'l',   预测 'i'  → 计算 loss_2
    # ...

    # 步骤 3：反向传播（计算梯度
    # 调用自动微分系统
    # 计算损失对所有参数的梯度
    # 每个 Value 对象的 .grad 属性被填充
    # Backward the loss, calculating the gradients with respect to all model parameters.
    loss.backward()

    # 步骤 4：参数更新（Adam 优化器）
    # Adam optimizer update: update the model parameters based on the corresponding gradients.
    lr_t = learning_rate * (1 - step / num_steps) # 学习率线性衰减
    # step=0:   lr_t = 0.01 * (1 - 0/500) = 0.01
    # step=250: lr_t = 0.01 * (1 - 250/500) = 0.005
    # step=499: lr_t = 0.01 * (1 - 499/500) ≈ 0.00002 作用：训练初期步长大（快速学习），后期步长小（精细调整）。
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad  # 梯度的移动平均
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2  # 梯度平方的移动平均
        m_hat = m[i] / (1 - beta1 ** (step + 1))  # 修正一阶动量
        v_hat = v[i] / (1 - beta2 ** (step + 1))  # 修正二阶动量； 初始阶段 m 和 v 偏向 0，需要修正
        p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam) # 自适应学习率：梯度大的参数步长小，梯度小的参数步长大；eps_adam 防止除零
        p.grad = 0  # 清空梯度，准备下一轮迭代

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}")

# 第三部分：推理/生成文本
# Inference: may the model babble back to us
temperature = 0.6 # in (0, 1], control the "creativity" of generated text, low to high
print("\n--- inference ---")
for sample_idx in range(20):
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    token_id = BOS
    print(f"sample {sample_idx+1}: ", end="")
    for pos_id in range(block_size):   # 最多生成 8 个字符
        logits = gpt(token_id, pos_id, keys, values)   # 前向传播
        probs = softmax([l / temperature for l in logits])   # 计算概率
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]   # 采样
        if token_id == BOS:   # 最多生成 8 个字符
            break
        print(itos[token_id], end="")
    print()
