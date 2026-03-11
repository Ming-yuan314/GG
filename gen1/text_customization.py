# ============================== 头部导入与全局基础配置 ==============================
# 系统/基础工具库
import argparse  # 命令行参数解析
import os  # 文件路径操作
import sys  # 模块搜索路径调整
import warnings  # 警告屏蔽
from packaging import version  # Python版本判断
from tqdm import tqdm  # 训练/生成进度条展示

# 数值/图像处理库
import numpy as np  # 数值计算
from PIL import ImageFile  # PIL图像加载
ImageFile.LOAD_TRUNCATED_IMAGES = True  # 允许加载截断的图像（避免部分图像加载报错）

# 深度学习核心库
import torch  # PyTorch核心
from torch import nn, optim  # 神经网络模块/优化器
from torchvision import transforms  # 图像变换
from torchvision.transforms import functional as TF  # 图像变换工具函数

# VQGAN+CLIP专属依赖（核心生成库）
from vqgan_clip.grad import *  # 梯度相关工具（如replace_grad/clamp_with_grad）
from vqgan_clip.helpers import *  # 辅助函数（如cutout裁剪、向量量化）
from vqgan_clip.masking import *  # 掩码相关（本代码未直接使用，预留）
from vqgan_clip.optimizers import *  # 自定义优化器（如DiffGrad/AdamP）

# VQGAN模型加载（Taming Transformers官方实现）
from omegaconf import OmegaConf  # 解析VQGAN的yaml配置文件
from taming.models import cond_transformer, vqgan  # VQGAN/条件Transformer模型

# CLIP模型加载（OpenAI跨模态模型）
from CLIP import clip  # CLIP文本/图像特征编码

# 自定义模块（需用户提前准备）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 允许导入GG下的tool包
from tool.utils import *  # 自定义工具：对比损失、随机采样、文本打乱等
from name import *  # 自定义名称：数据集类别名/艺术风格名列表（如imagenet_list1/style_name）

# 全局配置：工程化实用设置
torch.backends.cudnn.benchmark = False  # 关闭cudnn基准模式，保证实验可复现
warnings.filterwarnings('ignore')  # 屏蔽所有警告（减少日志冗余）
default_image_size = 224  # 默认生成图像尺寸（适配12GB及以上VRAM，显存小可调小）

# ============================== 命令行参数解析模块 ==============================
def parse():
    """
    功能：解析用户运行脚本时的命令行参数，将所有可调参数封装为args对象
    核心：覆盖VQGAN+CLIP生成的所有配置（模型/生成/优化/风格/实用配置），并预处理提示词
    返回：解析后的参数对象args
    """
    # 创建参数解析器，指定脚本描述
    vq_parser = argparse.ArgumentParser(description='Image generation using VQGAN+CLIP（类别+风格可控）')

    # ---------- 数据增强配置 ----------
    vq_parser.add_argument("-aug", "--augments", nargs='+', action='append', type=str,
                           choices=['Hf', 'Ji', 'Sh', 'Pe', 'Ro', 'Af', 'Et', 'Ts', 'Er'],
                           help="Enabled augments (latest cut method only)：启用的图像增强方式", 
                           default=[['Hf','Af', 'Pe', 'Ji', 'Er']], dest='augments')
    # ---------- 批量/设备配置 ----------
    vq_parser.add_argument("-batch", "--batch_size", type=int, help="批量生成图像数", default=8, dest='batch')
    vq_parser.add_argument("-cd", "--cuda_device", type=str, help="使用的CUDA设备（如cuda:0/cuda:1）", 
                           default="cuda:0", dest='cuda_device')
    # ---------- VQGAN模型配置 ----------
    vq_parser.add_argument("-ckpt", "--vqgan_checkpoint", type=str, help="VQGAN预训练权重路径",
                           default=f'checkpoint/VQGAN/vqgan_imagenet_f16_16384.ckpt', dest='vqgan_checkpoint')
    vq_parser.add_argument("-conf", "--vqgan_config", type=str, help="VQGAN配置文件（yaml）路径",
                           default=f'checkpoint/VQGAN/vqgan_imagenet_f16_16384.yaml', dest='vqgan_config')
    # ---------- Cutout裁剪配置（VQGAN+CLIP经典增强） ----------
    vq_parser.add_argument("-cutm", "--cut_method", type=str, help="Cutout裁剪方式", 
                           choices=['original', 'latest'], default='latest', dest='cut_method')
    vq_parser.add_argument("-cutp", "--cut_power", type=float, help="Cutout裁剪功率（控制裁剪权重）", 
                           default=1., dest='cut_pow')
    vq_parser.add_argument("-cuts", "--num_cuts", type=int, help="每次裁剪的子图数量", 
                           default=32, dest='cutn')
    # ---------- 可复现配置 ----------
    vq_parser.add_argument("-d", "--deterministic", action='store_true', help="是否开启cudnn确定性算法（保证复现）",
                           dest='cudnn_determinism')
    # ---------- 生成迭代配置 ----------
    vq_parser.add_argument("-i", "--iterations", type=int, help="单样本生成的迭代次数", 
                           default=400, dest='max_iterations')
    vq_parser.add_argument("-se", "--save_every", type=int, help="保存图像的迭代间隔（默认最后一步保存）", 
                           default=399, dest='display_freq')
    # ---------- 初始值配置（本代码未使用，预留） ----------
    vq_parser.add_argument("-ii", "--init_image", type=str, help="初始图像路径（从图像初始化生成）", 
                           default=None, dest='init_image')
    vq_parser.add_argument("-in", "--init_noise", type=str, help="初始噪声类型（pixels/gradient）", 
                           default=None, dest='init_noise')
    vq_parser.add_argument("-iw", "--init_weight", type=float, help="初始值正则化权重（防止特征发散）", 
                           default=0.005, dest='init_weight')
    # ---------- 提示词配置 ----------
    vq_parser.add_argument("-ip", "--image_prompts", type=str, help="图像提示词/目标图像（|分割多图像）", 
                           default=[], dest='image_prompts')
    vq_parser.add_argument("-p", "--prompts", type=str, help="文本提示词（^分割多段|分割多提示）", 
                           default='', dest='prompts')
    # ---------- 优化器配置 ----------
    vq_parser.add_argument("-lr", "--learning_rate", type=float, help="生成的学习率", 
                           default=0.1, dest='step_size')
    vq_parser.add_argument("-opt", "--optimiser", type=str, help="生成使用的优化器",
                           choices=['Adam', 'AdamW', 'Adagrad', 'Adamax', 'DiffGrad', 'AdamP', 'RAdam', 'RMSprop'],
                           default='Adam', dest='optimiser')
    # ---------- CLIP模型配置 ----------
    vq_parser.add_argument("-m", "--clip_model", type=str, help="CLIP模型类型（如ViT-B/32, RN50）",
                           default='ViT-B/32', dest='clip_model')
    # ---------- 噪声提示词（本代码未使用，预留） ----------
    vq_parser.add_argument("-nps", "--noise_prompt_seeds", nargs="*", type=int, help="噪声提示词种子", 
                           default=[], dest='noise_prompt_seeds')
    vq_parser.add_argument("-npw", "--noise_prompt_weights", nargs="*", type=float, help="噪声提示词权重",
                           default=[], dest='noise_prompt_weights')
    # ---------- 输出配置 ----------
    vq_parser.add_argument("-o", "--output", type=str, help="默认输出文件名（本代码重写了保存逻辑）", 
                           default="output.png", dest='output')
    # ---------- 缩放配置（本代码未使用，预留） ----------
    vq_parser.add_argument("-zs", "--zoom_start", type=int, help="开始缩放的迭代次数", 
                           default=0, dest='zoom_start')
    vq_parser.add_argument("-zsc", "--zoom_scale", type=float, help="每次缩放的比例", 
                           default=0.99, dest='zoom_scale')
    vq_parser.add_argument("-zse", "--zoom_save_every", type=int, help="缩放图像的保存间隔", 
                           default=10, dest='zoom_frequency')
    vq_parser.add_argument("-zsx", "--zoom_shift_x", type=int, help="缩放时x轴偏移像素数", 
                           default=0, dest='zoom_shift_x')
    vq_parser.add_argument("-zsy", "--zoom_shift_y", type=int, help="缩放时y轴偏移像素数", 
                           default=0, dest='zoom_shift_y')
    # ---------- 数据集/类别/风格生成核心配置 ----------
    vq_parser.add_argument("-ds", "--dataset", type=str, default='imagenet', 
                           help="目标数据集（caltech101/oxford_flowers/imagenet）", dest='dataset')
    vq_parser.add_argument("-num_pcls", "--num_perclass", type=int, default=16, 
                           help="每个类别生成的样本数", dest='num_perclass')
    vq_parser.add_argument("-pe", "--prompt_epoch", type=int, default=20, 
                           help="风格-类别提示词的优化轮数", dest='prompt_epoch')
    vq_parser.add_argument("-pb", "--prompt_batch", type=int, default=64, 
                           help="提示词优化的批量大小", dest='prompt_batch')
    vq_parser.add_argument("-els", "--entro_loss_scale", type=float, default=0.05, 
                           help="熵损失的缩放系数（增强类别确定性）", dest='entro_loss_scale')
    vq_parser.add_argument("-s", "--size", nargs=2, type=int, help="生成图像尺寸（宽 高），需为16的整数倍",
                           default=[default_image_size, default_image_size], dest='size')
    vq_parser.add_argument("-sd", "--seed", type=int, help="随机种子（保证复现）", 
                           default=42, dest='seed')

    # 解析所有参数
    args = vq_parser.parse_args()
    # 设置cudnn确定性：开启后实验结果可复现，代价是速度稍慢
    torch.backends.cudnn.deterministic = args.cudnn_determinism

    # 预处理文本提示词：按^分割多段故事/按|分割多提示词，本代码取第一段作为基础提示
    if args.prompts:
        story_phrases = [phrase.strip() for phrase in args.prompts.split("^")]  # ^分割多段
        all_phrases = [phrase.split("|") for phrase in story_phrases]          # |分割多提示
        args.prompts = all_phrases[0]  # 取第一段提示词作为核心提示

    # 预处理图像提示词：按|分割多个图像路径，去除首尾空格
    if args.image_prompts:
        args.image_prompts = args.image_prompts.split("|")
        args.image_prompts = [image.strip() for image in args.image_prompts]

    return args

# ============================== 核心损失类：CLIP提示词损失计算 ==============================
class Prompt(nn.Module):
    """
    功能：计算「生成图像的CLIP特征」与「风格-类别融合的CLIP文本特征」的距离损失
    核心：VQGAN+CLIP的核心损失类，通过最小化该损失让图像匹配文本提示词
    特性：支持提示词权重、损失停止阈值，保留梯度的同时防止损失过小导致梯度消失
    """
    def __init__(self, embed, weight=1., stop=float('-inf')):
        """
        初始化函数
        :param embed: CLIP文本特征嵌入（优化后的风格-类别融合嵌入，[1, 512]）
        :param weight: 该提示词的损失权重，控制提示词的重要性
        :param stop: 损失停止阈值，距离小于该值时梯度置为阈值，防止梯度消失
        """
        super().__init__()
        # 注册为模型缓冲区：不参与梯度更新，但随模型移动到指定设备（CUDA/CPU）
        self.register_buffer('embed', embed)    # 保存CLIP文本嵌入
        self.register_buffer('weight', torch.as_tensor(weight))  # 保存提示词权重
        self.register_buffer('stop', torch.as_tensor(stop))      # 保存损失停止阈值

    def forward(self, input):
        """
        前向传播：计算图像-文本特征的球面距离损失（CLIP专属距离计算）
        :param input: 生成图像的CLIP特征嵌入，[batch*cutn, 512]
        :return: 平均后的距离损失，标量
        """
        # 特征归一化：CLIP特征是单位球面分布，必须归一化后计算距离
        input_normed = F.normalize(input.unsqueeze(1), dim=2)  # [B*C,1,512] → 扩维方便广播
        embed_normed = F.normalize(self.embed.unsqueeze(0), dim=2)  # [1,1,512] → 扩维方便广播

        # 计算球面距离：CLIP官方推荐的距离计算方式，比欧式距离更贴合CLIP特征分布
        # 公式：d = 2 * arcsin( ||x - y|| / 2 )^2 ，x/y为归一化后的特征
        dists = input_normed.sub(embed_normed).norm(dim=2).div(2).arcsin().pow(2).mul(2)
        
        # 权重符号控制：支持负权重（反向提示词，如"不要天空"）
        dists = dists * self.weight.sign()
        
        # 梯度替换：距离小于stop时，将梯度替换为stop，防止损失过小导致梯度消失
        # replace_grad是vqgan_clip库的工具函数，保留前向计算值，替换反向梯度
        return self.weight.abs() * replace_grad(dists, torch.maximum(dists, self.stop)).mean()

# ============================== 辅助函数1：拆分提示词与权重/阈值 ==============================
def split_prompt(prompt):
    """
    功能：拆分提示词字符串，提取纯提示词、权重、停止阈值
    支持格式："提示词:权重:停止阈值"，缺省部分使用默认值（权重1，阈值-∞）
    :param prompt: 输入的提示词字符串（如"a dog in oil style:1.2:-0.5"）
    :return: 纯提示词(str)、权重(float)、停止阈值(float)
    """
    vals = prompt.rsplit(':', 2)  # 从右侧分割2次，避免提示词内包含:的情况
    vals = vals + ['', '1', '-inf'][len(vals):]  # 补全默认值：缺省则为('',1,-inf)
    return vals[0], float(vals[1]), float(vals[2])

# ============================== 辅助函数2：加载VQGAN预训练模型 ==============================
def load_vqgan_model(config_path, checkpoint_path):
    """
    功能：加载Taming Transformers官方的VQGAN预训练模型，支持3种VQGAN类型
    核心：初始化模型并加载权重，设为评估模式（仅前向生成，不训练），删除损失模块节省显存
    :param config_path: VQGAN的yaml配置文件路径
    :param checkpoint_path: VQGAN的ckpt预训练权重路径
    :return: 加载完成的VQGAN模型（eval模式，无梯度）
    """
    global gumbel  # 全局变量：标记是否为GumbelVQ模型（两种VQGAN的向量量化逻辑不同）
    gumbel = False  # 默认是标准VQModel

    # 解析VQGAN的yaml配置文件
    config = OmegaConf.load(config_path)
    
    # 加载标准VQModel（最常用的VQGAN类型）
    if config.model.target == 'taming.models.vqgan.VQModel':
        model = vqgan.VQModel(**config.model.params)  # 按配置初始化模型
        model.init_from_ckpt(checkpoint_path)         # 从权重文件加载参数
    # 加载GumbelVQ模型（基于Gumbel软量化的VQGAN）
    elif config.model.target == 'taming.models.vqgan.GumbelVQ':
        model = vqgan.GumbelVQ(**config.model.params)
        model.init_from_ckpt(checkpoint_path)
        gumbel = True  # 标记为GumbelVQ
    # 加载条件Transformer的VQGAN底座（仅用其第一阶段的VQGAN）
    elif config.model.target == 'taming.models.cond_transformer.Net2NetTransformer':
        parent_model = cond_transformer.Net2NetTransformer(**config.model.params)
        parent_model.init_from_ckpt(checkpoint_path)
        model = parent_model.first_stage_model  # 提取Transformer中的VQGAN模型
    # 不支持的模型类型
    else:
        raise ValueError(f'未知的VQGAN模型类型: {config.model.target}')

    del model.loss  # 删除损失模块：生成阶段无需计算VQGAN原始损失，节省显存
    # 设为评估模式+关闭梯度：仅用于前向生成，不训练
    return model.eval().requires_grad_(False)

# ============================== 核心函数1：VQGAN特征解码为图像 ==============================
def synth(z):
    """
    功能：将可优化的VQGAN向量量化特征z，通过VQGAN解码为图像张量
    核心：VQGAN+CLIP的核心桥梁——将特征级优化结果转换为像素图像
    :param z: 可优化的VQGAN特征，[batch, e_dim, toksY, toksX]
    :return: 生成的图像张量，[batch, 3, H, W]，值范围[0,1]
    """
    # 向量量化：将连续特征z映射到VQGAN的离散码本（标准VQModel/GumbelVQ区分处理）
    if gumbel:
        # GumbelVQ的量化：embed.weight是码本权重
        z_q = vector_quantize(z.movedim(1, 3), model.quantize.embed.weight).movedim(3, 1)
    else:
        # 标准VQModel的量化：embedding.weight是码本权重
        z_q = vector_quantize(z.movedim(1, 3), model.quantize.embedding.weight).movedim(3, 1)
    
    # VQGAN解码+像素值归一化：
    # model.decode(z_q) → 输出值范围[-1,1]，add(1).div(2) → 转换为[0,1]
    # clamp_with_grad：带梯度的裁剪，将值限制在[0,1]，同时保留梯度（普通clamp会截断梯度）
    return clamp_with_grad(model.decode(z_q).add(1).div(2), 0, 1)

# ============================== 实用函数1：保存生成图像并打印损失 ==============================
@torch.inference_mode()  # 关闭梯度计算，节省显存和计算资源（替代torch.no_grad()，更高效）
def checkin(i, losses):
    """
    功能：按指定间隔保存生成的图像，并打印当前迭代的损失信息
    核心：工程化函数，实现图像的标准化保存（按数据集/类别/风格分层）
    :param i: 当前迭代次数
    :param losses: 当前的损失列表（包含各部分损失）
    """
    # 格式化损失字符串，方便打印查看
    losses_str = ', '.join(f'{loss.item():g}' for loss in losses)
    tqdm.write(f'i: {i}, loss: {sum(losses).item():g}, losses: {losses_str}')
    
    # 将VQGAN特征解码为图像张量
    out = synth(z)
    
    # 构建保存路径：datapool/数据集名/类别名/风格名（分层保存，方便后续加载）
    path = os.path.join(root, cls, style)
    if not os.path.exists(path):
        os.makedirs(path)  # 递归创建目录，不存在则创建
    
    # 遍历批量中的每张图像，保存为PNG
    for batch_idx, img_tensor in enumerate(out):
        img_pil = TF.to_pil_image(img_tensor.cpu())  # 张量转PIL图像（需移到CPU）
        output_path = os.path.join(path, f"{batch_idx}_{id}.png")  # 文件名：批量索引_样本ID.png
        img_pil.save(output_path)

# ============================== 核心函数2：计算图像生成的总损失 ==============================
def ascend_txt(cls_id):
    """
    功能：计算单步迭代的总损失，是VQGAN+CLIP生成的核心优化目标
    核心：总损失由4部分组成，兼顾「风格贴合、类别准确、特征稳定、分布集中」
    :param cls_id: 当前生成的目标类别ID（保证类别约束）
    :return: 损失列表（各部分损失单独返回，方便查看和调试）
    """
    global i  # 全局迭代计数器，用于正则化损失的权重衰减
    
    # 第一步：将可优化特征z解码为图像
    out = synth(z)
    
    # 第二步：提取生成图像的CLIP特征
    # make_cutouts：对图像进行Cutout增强，随机裁剪cutn个子图（提升生成鲁棒性）
    # normalize：CLIP官方的图像归一化（固定均值方差）
    # perceptor.encode_image：CLIP编码为图像特征嵌入
    iii = perceptor.encode_image(normalize(make_cutouts(out))).float()
    
    result = []  # 损失列表，保存各部分损失

    # 损失1：初始值正则化损失（防止生成特征z偏离初始值过远，避免发散）
    if args.init_weight:
        # 权重随迭代次数衰减：1/(i*2+1)，后期弱化正则化，让模型自由优化
        reg_weight = (1 / torch.tensor(i * 2 + 1)) * args.init_weight
        result.append(F.mse_loss(z, torch.zeros_like(z_orig)) * reg_weight / 2)

    # 损失2：CLIP文本-图像距离损失（核心损失）→ 让图像匹配风格-类别融合的提示词
    for prompt in pMs:
        result.append(prompt(iii))

    # 损失3：类别分类损失 + 熵损失（保证生成图像的类别准确性，增强类别确定性）
    image_embed = F.normalize(iii, p=2, dim=1)  # 归一化图像CLIP特征
    # 计算图像特征与所有类别文本特征的相似度（CLIP的logit计算方式）
    logits = perceptor.logit_scale.exp() * image_embed @ all_cls_tokens.t()
    output_prob = logits.softmax(dim=-1)  # 转换为类别概率分布
    # 熵损失：(p*logp).sum → 概率分布越分散，熵越大；加入负号后，最小化熵=让分布更集中
    output_entropy = (output_prob * torch.log(output_prob)).sum(dim=1).mean()
    # 构建类别目标：批量中所有样本的目标类别都是cls_id
    targets = torch.full((logits.size(0),), cls_id, dtype=torch.long, device=device)
    # 分类损失=交叉熵损失 + 熵损失×缩放系数 → 既保证分类正确，又保证类别概率集中
    loss2 = F.cross_entropy(logits, targets) + args.entro_loss_scale * output_entropy
    result.append(loss2)

    return result  # 返回各部分损失，后续求和后反向传播

# ============================== 核心函数3：单步迭代优化（生成的核心循环） ==============================
def train(i, cls_id):
    """
    功能：实现单步迭代的优化流程，是图像生成的循环核心
    流程：清空梯度 → 计算总损失 → 反向传播 → 优化器更新 → 特征裁剪（保证有效性）
    :param i: 当前迭代次数
    :param cls_id: 当前生成的目标类别ID
    """
    # 清空优化器梯度：set_to_none=True比zero_grad()更高效，适合大模型/大批量
    opt.zero_grad(set_to_none=True)
    # 计算所有损失
    lossAll = ascend_txt(cls_id)

    # 按指定间隔保存图像并打印损失
    if i % args.display_freq == 0:
        checkin(i, lossAll)

    # 总损失求和，反向传播计算梯度
    loss = sum(lossAll)
    loss.backward()
    # 优化器更新可优化特征z的参数
    opt.step()

    # 特征裁剪：保证z的数值在VQGAN码本的最大/最小值范围内，防止生成无效特征
    # torch.inference_mode()：关闭梯度，仅做数值操作
    with torch.inference_mode():
        z.copy_(z.maximum(z_min).minimum(z_max))

# ============================== 主函数入口：代码执行的核心流程 ==============================
if __name__ == '__main__':
    """
    主函数执行流程：
    1. 解析命令行参数 → 2. 加载VQGAN/CLIP预训练模型 → 3. 初始化数据集/类别/风格配置 →
    4. 对比学习优化风格-类别融合提示词 → 5. 初始化Cutout增强/VQGAN特征参数 → 6. 断点续跑初始化 →
    7. 批量生成图像（核心循环） → 8. 生成完成，打印统计信息
    """
    # 步骤1：解析命令行参数
    args = parse()

    # 步骤2：加载VQGAN和CLIP预训练模型，初始化设备
    device = torch.device(args.cuda_device)  # 设定使用的设备（CUDA/CPU）
    # 加载VQGAN模型并移到指定设备
    model = load_vqgan_model(args.vqgan_config, args.vqgan_checkpoint).to(device)
    # 判断是否使用JIT编译CLIP：PyTorch1.8.0以下版本需要JIT，以上版本无需
    jit = True if version.parse(torch.__version__) < version.parse('1.8.0') else False
    # 加载CLIP模型：返回(model, preprocess)，取model部分
    # eval()：评估模式 | requires_grad_(False)：关闭梯度 | to(device)：移到指定设备
    perceptor = clip.load(args.clip_model, device=device, jit=jit)[0].eval().requires_grad_(False).to(device)

    # 步骤3：初始化数据集/类别/风格基础配置
    # 数据集根目录：datapool/数据集名（如datapool/imagenet）
    root = os.path.join("datapool", args.dataset)
    # 按不同数据集初始化：类别列表、类别数、类别基础提示词
    if args.dataset == 'caltech101':
        cls_list = caltech_name  # 从name.py导入Caltech101类别名
        class_num = len(cls_list)
        prompts = [f"a photo of a {cls}." for cls in cls_list]  # 类别基础提示词
    elif args.dataset == 'oxford_flowers':
        cls_list = flower_name  # 从name.py导入牛津花卉类别名
        cls_list = [cls.replace('_', ' ') for cls in cls_list]  # 替换下划线为空格，适配CLIP
        class_num = len(cls_list)
        prompts = [f"a photo of a {cls}, a type of flower." for cls in cls_list]  # 花卉专属提示词
    elif args.dataset == 'imagenet':
        cls_list = imagenet_list1  # 从name.py导入ImageNet类别名
        class_num = len(cls_list)
        prompts = [f"a photo of a {cls}." for cls in cls_list]
    # 预计算所有类别的CLIP文本特征嵌入，并归一化（CLIP特征必须归一化）
    all_cls_tokens = perceptor.encode_text(clip.tokenize(prompts).to(device)).float()
    all_cls_tokens = F.normalize(all_cls_tokens, p=2, dim=1)

    # 步骤4：对比学习优化风格-类别融合提示词（本代码核心创新点）
    # 4.1 提取艺术风格的CLIP令牌嵌入，构建风格模板
    style_template = []
    for style in style_name:  # style_name从name.py导入（如油画/水彩/卡通等艺术风格）
        txt = clip.tokenize(style)[:, 1].to(device)  # 取风格名的第2个令牌（跳过CLS起始令牌）
        style_token = perceptor.encode_token(txt)[0]  # 编码为CLIP令牌嵌入
        style_template.append(style_token)
    style_template_tensor = torch.stack(style_template)  # 风格模板张量 [风格数, 512]

    # 4.2 生成「类别×风格」的可优化向量，分配样本（每类生成num_perclass个）
    style_count = style_template_tensor.size(0)  # 风格的数量
    total_samples = class_num * args.num_perclass  # 生成的总样本数
    initial_embeddings_list = []  # 初始化可优化的风格嵌入列表
    indices = []  # 记录每个样本对应的风格索引（后续保存图像时使用）
    # 循环生成，直到达到总样本数
    for _ in range((total_samples + class_num - 1) // class_num):
        for style_index in range(style_count):
            style_embedding = style_template_tensor[style_index].unsqueeze(0)  # [1,512]
            # 将单个风格嵌入复制到所有类别，实现「一类多风格」
            repeated_style_embeddings = style_embedding.repeat(class_num, 1)
            initial_embeddings_list.append(repeated_style_embeddings)
            indices.extend([style_index] * class_num)  # 记录风格索引
            if len(initial_embeddings_list) * class_num >= total_samples:
                break
    # 拼接并截断到总样本数，转为PyTorch可优化参数（开启梯度）
    initial_embeddings = torch.cat(initial_embeddings_list, dim=0)[:total_samples]
    optimizable_vector = nn.Parameter(initial_embeddings)
    # 初始化提示词优化的优化器（SGD）
    optimizer = optim.SGD([optimizable_vector], lr=0.01)

    # 4.3 对比学习训练：优化风格嵌入与类别文本的融合效果
    for epoch in range(args.prompt_epoch):
        # 随机采样批量样本：返回样本ID和对应的风格向量（从utils.py导入）
        ids, style_vectors = select_random_samples(args.prompt_batch, optimizable_vector, class_num)
        all_cls_embedding = []  # 负样本嵌入：当前风格-类别融合嵌入
        positive_all_cls_embedding = []  # 正样本嵌入：打乱风格前缀的融合嵌入
        loss = 0
        # 遍历采样的样本，生成正负样本的融合嵌入
        for id, style_vector in zip(ids, style_vectors):
            cls = cls_list[id.item()]
            prompt = f"{cls} in the style of"  # 基础提示词：类别+风格前缀
            txt = clip.tokenize(prompt).to(device)  # CLIP文本分词
            eot = txt.argmax(dim=-1)  # 找到EOT令牌位置（文本结束位置）
            cls_token = perceptor.encode_token(txt)  # 编码为CLIP令牌嵌入 [B,77,512]
            cls_token[:, eot] = style_vector  # 核心操作：替换EOT令牌为可优化的风格嵌入
            cls_embedding = perceptor.text_embedding(cls_token, eot)  # 生成完整的文本嵌入
            all_cls_embedding.append(cls_embedding)

            # 生成正样本提示词：打乱风格前缀的文本（如"in the style of"→"style of the in"）
            positive_prompt = cls + " " + shuffle_text("in the style of")  # shuffle_text从utils.py导入
            positive_txt = clip.tokenize(positive_prompt).to(device)
            positive_cls_token = perceptor.encode_token(positive_txt)
            positive_cls_token[:, eot] = style_vector  # 同样替换EOT为风格嵌入
            positive_cls_embedding = perceptor.text_embedding(positive_cls_token, eot)
            positive_all_cls_embedding.append(positive_cls_embedding)
        # 计算对比损失（infoNCE）：正样本对相似度 > 负样本对相似度
        for id in range(len(all_cls_embedding)):
            # 负样本：除当前样本外的所有融合嵌入
            neg_embeddings = [x for j, x in enumerate(all_cls_embedding) if j != id]
            loss += contrastive_loss((all_cls_embedding[id], positive_all_cls_embedding[id]), neg_embeddings)
        # 平均批量损失，反向传播更新风格嵌入
        loss = loss / args.prompt_batch
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # 提示词优化完成，分离梯度：后续仅作为固定嵌入使用，不再更新
    optimizable_vector = optimizable_vector.detach()

    # 步骤5：初始化Cutout增强、VQGAN特征参数、CLIP图像归一化
    # 5.1 Cutout增强配置：CLIP的输入分辨率（如ViT-B/32为224）
    cut_size = perceptor.visual.input_resolution
    # VQGAN解码器的下采样倍数（通常为16，2^(分辨率层数-1)）
    f = 2**(model.decoder.num_resolutions - 1)
    # 选择Cutout裁剪方式（最新版/原始版）
    if args.cut_method == 'latest':
        make_cutouts = MakeCutouts(args, cut_size, args.cutn)
    elif args.cut_method == 'original':
        make_cutouts = MakeCutoutsOrig(args, cut_size, args.cutn)
    # 计算VQGAN特征图的尺寸（生成图像尺寸必须是f的整数倍）
    toksX, toksY = args.size[0] // f, args.size[1] // f
    sideX, sideY = toksX * f, toksY * f  # 实际生成的图像尺寸（整除后）

    # 5.2 VQGAN向量量化参数配置（区分标准VQModel/GumbelVQ）
    if gumbel:
        e_dim = 256  # GumbelVQ的码本维度
        n_toks = model.quantize.n_embed  # GumbelVQ的码本大小
        # 码本权重的最大/最小值：用于后续特征z的裁剪
        z_min = model.quantize.embed.weight.min(dim=0).values[None, :, None, None]
        z_max = model.quantize.embed.weight.max(dim=0).values[None, :, None, None]
    else:
        e_dim = model.quantize.e_dim  # 标准VQModel的码本维度
        n_toks = model.quantize.n_e  # 标准VQModel的码本大小
        z_min = model.quantize.embedding.weight.min(dim=0).values[None, :, None, None]
        z_max = model.quantize.embedding.weight.max(dim=0).values[None, :, None, None]

    # 5.3 CLIP官方的图像归一化参数（固定均值和方差，不可修改）
    normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                     std=[0.26862954, 0.26130258, 0.27577711])

    # 打印运行信息，方便用户查看配置
    print('Using device:', device)
    print('Optimising using:', args.optimiser)
    # 设置随机种子，保证实验可复现
    seed = args.seed if args.seed is not None else torch.seed()
    torch.manual_seed(seed)
    print('Using seed:', seed)

    # 步骤6：断点续跑初始化（统计已完成的样本，避免重复生成）
    total_samples = optimizable_vector.size(0)  # 总样本数
    completed_samples = 0  # 已完成的样本数
    skipped_samples = 0    # 跳过的已完成样本数
    print("Checking existing samples...")
    # 遍历所有样本，检查是否已生成并保存
    for check_id in range(total_samples):
        check_style = style_name[indices[check_id]]  # 样本对应的风格名
        check_cls = cls_list[check_id % class_num]   # 样本对应的类别名
        check_path = os.path.join(root, check_cls, check_style)  # 样本保存路径
        if os.path.exists(check_path):
            all_exist = True
            # 检查批量中的所有图像是否都存在
            for batch_idx in range(args.batch):
                output_path = os.path.join(check_path, f"{batch_idx}_{check_id}.png")
                if not os.path.exists(output_path):
                    all_exist = False
                    break
            if all_exist:
                completed_samples += 1
    # 打印样本统计信息
    remaining_samples = total_samples - completed_samples
    print(f"Total samples: {total_samples}, Already completed: {completed_samples}, Remaining: {remaining_samples}")
    # 创建全局进度条，展示整体生成进度
    main_pbar = tqdm(total=total_samples, desc="Overall Progress", 
                     initial=completed_samples, unit="sample",
                     bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')

    # 步骤7：批量生成图像（核心循环）
    for id in range(optimizable_vector.size(0)):
        # 7.1 获取当前样本的风格/类别信息
        style_token = optimizable_vector[id]  # 优化后的风格嵌入
        style = style_name[indices[id]]       # 风格名
        cls = cls_list[id % class_num]        # 类别名
        cls_id = id % class_num               # 类别ID

        # 7.2 断点续跑检查：若所有图像已存在，跳过当前样本
        path = os.path.join(root, cls, style)
        all_files_exist = True
        if os.path.exists(path):
            for batch_idx in range(args.batch):
                output_path = os.path.join(path, f"{batch_idx}_{id}.png")
                if not os.path.exists(output_path):
                    all_files_exist = False
                    break
        else:
            all_files_exist = False
        if all_files_exist:
            skipped_samples += 1
            main_pbar.set_postfix({"Skipped": skipped_samples, "Current": f"{cls}/{style}"})
            main_pbar.update(1)
            continue

        # 7.3 生成风格-类别融合的CLIP文本嵌入（核心：替换EOT令牌为优化后的风格嵌入）
        prompt = f"a {cls} in the style of {style}."  # 最终的生成提示词
        txt = clip.tokenize(prompt).to(device)
        eot = txt.argmax(dim=-1)  # EOT令牌位置
        cls_token = perceptor.encode_token(txt)  # 令牌嵌入
        cls_token[:, eot] = style_token  # 替换EOT为优化后的风格嵌入
        embed = perceptor.text_embedding(cls_token, eot).float()  # 完整的文本嵌入

        # 7.4 初始化可优化的VQGAN特征z（从随机离散码本采样开始）
        # 随机生成码本索引：[batch, toksY*toksX]
        one_hot = F.one_hot(torch.randint(n_toks, [args.batch, toksY * toksX], device=device), n_toks).float()
        # 将离散索引映射为连续特征z（区分VQModel/GumbelVQ）
        if gumbel:
            z = one_hot @ model.quantize.embed.weight
        else:
            z = one_hot @ model.quantize.embedding.weight
        # 调整z的形状为PyTorch标准格式：[batch, e_dim, toksY, toksX]
        z = z.view([-1, toksY, toksX, e_dim]).permute(0, 3, 1, 2)
        z_orig = z.clone()  # 保存初始z，用于正则化损失
        z.requires_grad_(True)  # 开启梯度，将z设为可优化参数（核心！）

        # 7.5 初始化Prompt损失模块
        pMs = []
        txt, weight, stop = split_prompt(prompt)
        pMs.append(Prompt(embed, weight, stop).to(device))

        # 7.6 初始化生成的优化器（从vqgan_clip库导入，支持多种优化器）
        opt, z = get_opt(args.optimiser, z, args.step_size)

        # 7.7 单样本的迭代生成循环
        i = 0  # 单样本的迭代计数器
        sample_desc = f"Sample {id+1}/{total_samples}: {cls} ({style})"  # 进度条描述
        # 创建单样本的迭代进度条
        with tqdm(total=args.max_iterations, desc=sample_desc, leave=False, 
                  unit="iter", bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as iter_pbar:
            while i < args.max_iterations:
                train(i, cls_id)  # 单步优化
                i += 1
                iter_pbar.update(1)  # 更新迭代进度条

        # 7.8 更新全局进度条
        main_pbar.set_postfix({"Skipped": skipped_samples, "Current": f"{cls}/{style}"})
        main_pbar.update(1)

    # 步骤8：生成完成，关闭进度条并打印统计信息
    main_pbar.close()
    print(f"\nGeneration complete! Total: {total_samples}, Skipped: {skipped_samples}, Generated: {total_samples - skipped_samples}")