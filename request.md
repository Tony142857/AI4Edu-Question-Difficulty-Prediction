# AI 赋能智慧教育 (AI For Edu)

本项目要求基于 PyTorch 深度学习框架，复现及改进教育领域（AI + Education）的经典算法。项目设计遵循 **“现有代码复现/改进 + Web 端展示”** 的思路，需要完成从数据处理、模型构建、多数据集对比实验到 Web 系统开发的完整流程。

## 选题：题目难度预测 (Question Difficulty Prediction)

- **核心任务：**基于 NLP 技术，读取题目的文本内容，预测其难度值（0-1）或难度等级。（可以适当扩展）

- **推荐模型**：Bi-LSTM + Attention或者其他更优秀的模型

- **参考资源**：
  
    `github.com/karin0018/Question-Difficulty-Prediction`或其他

**参考文件结构要求**(可以根据项目具体需求适当修改）：

```
item/
├── data/               # 存放数据样例 (不要放几百MB的完整数据！)
│   └── sample.csv      # 只放几行样例供运行测试
├── models/             # 存放模型定义代码
│   └── dkt_model.py
├── saved_models/       # (可选) 存放训练好的 .pth 权重
├── app.py              # Streamlit 系统启动文件
├── train.py            # 训练脚本
├── utils.py            # 工具函数
├── requirements.txt    # 依赖库列表 (pip freeze > requirements.txt)
├── .gitignore          # 必须包含 *.pyc, data/, __pycache__/
└── README.md           # 项目说明文档
```

**README.md 必须包含**：

1. **项目简介**：做了什么，用了什么模型。

2. **运行步骤**：如何安装依赖，如何下载完整数据（附链接），如何运行 `train.py` 和 `app.py`。

3. **实验结果**：不同数据集上的对比结果表和 Loss 截图。


