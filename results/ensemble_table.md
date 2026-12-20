# 集成结果汇总

### 同模型 Seed 集成（多种子预测平均）

| 数据集 | 任务 | 模型 | 输入 | Seeds | 方法 | 主指标 |
|---|---|---|---|---|---|---|
| dtqdc | regression | bilstm_attn+ensemble | qo | 3 | mean_score | RMSE=0.1275, MAE=0.0973, R²=0.2999 |
| dtqdc | regression | ms_attn_net+ensemble | qo | 3 | mean_score | RMSE=0.1184, MAE=0.0821, R²=0.3955 |
| dtqdc | regression | qdp_transformer+ensemble | qo | 3 | mean_score | RMSE=0.1198, MAE=0.0812, R²=0.3817 |
| dtqdc | regression | transformer+ensemble | qo | 2 | mean_score | RMSE=0.1156, MAE=0.0781, R²=0.4247 |
| dtqdc | ordinal | bilstm_attn+ensemble | qo | 3 | mean_boundary_threshold | Acc=0.3971, MacroF1=0.3775, QWK=0.5893 |
| dtqdc | ordinal | ms_attn_net+ensemble | qo | 3 | mean_boundary_threshold | Acc=0.3790, MacroF1=0.3704, QWK=0.6046 |
| dtqdc | ordinal | qdp_transformer+ensemble | qo | 2 | mean_boundary_threshold | Acc=0.3850, MacroF1=0.3848, QWK=0.6193 |
| racepp | classification | bilstm_attn+ensemble | qoc | 3 | mean_prob_argmax | Acc=0.7692, MacroF1=0.7182, QWK=0.6795 |
| racepp | ordinal | ms_attn_net+ensemble | qoc | 3 | mean_boundary_threshold | Acc=0.7451, MacroF1=0.6971, QWK=0.6584 |
| racepp | ordinal | bilstm_attn+ensemble | qoc | 3 | mean_boundary_threshold | Acc=0.7703, MacroF1=0.7230, QWK=0.6853 |
| racepp | ordinal | transformer+ensemble | qoc | 2 | mean_boundary_threshold | Acc=0.8325, MacroF1=0.8139, QWK=0.7755 |
| racepp | ordinal | qdp_transformer+ensemble | qoc | 3 | mean_boundary_threshold | Acc=0.8252, MacroF1=0.8248, QWK=0.7839 |
| qdiff | classification | transformer+ensemble | q | 2 | mean_prob_argmax | Acc=0.6901, MacroF1=0.6720, QWK=0.6157 |
| qdiff | classification | bilstm_attn+ensemble | q | 3 | mean_prob_argmax | Acc=0.6550, MacroF1=0.6318, QWK=0.5110 |
| qdiff | ordinal | ms_attn_net+ensemble | q | 3 | mean_boundary_threshold | Acc=0.5819, MacroF1=0.5484, QWK=0.5103 |
| qdiff | ordinal | qdp_transformer+ensemble | q | 2 | mean_boundary_threshold | Acc=0.5848, MacroF1=0.5456, QWK=0.5684 |
| qdiff | ordinal | bilstm_attn+ensemble | q | 3 | mean_boundary_threshold | Acc=0.6667, MacroF1=0.6388, QWK=0.5283 |

### 跨架构 Stacking 集成（验证集寻优权重 + 测试集评估）

| 数据集 | 任务 | 参与架构数 | 验证集最优权重配比 | 测试集主指标 |
|---|---|---|---|---|
| dtqdc | ordinal | 5 | bilstm_attn(qo):0.159, ms_attn_net(qo):0.063, tfidf_logreg(qo):0.389, transformer(qo):0.380 | Acc=0.4646, MacroF1=0.4515, QWK=0.6589 |
| dtqdc | regression | 7 | bilstm(qo):0.023, bilstm_attn(q):0.057, bilstm_attn(qo):0.071, ms_attn_net(qo):0.259, qdp_transformer(qo):0.052, tfidf_ridge(qo):0.038, transformer(qo):0.501 | RMSE=0.1130, MAE=0.0781, R²=0.4496 |
| qdiff | classification | 6 | bilstm(q):0.214, bilstm_attn(q):0.041, bilstm_attn(qc):0.307, qdp_transformer(q):0.083, tfidf_logreg(q):0.144, transformer(q):0.211 | Acc=0.6813, MacroF1=0.6634, QWK=0.5873 |
| qdiff | ordinal | 4 | ms_attn_net(q):0.429, qdp_transformer(q):0.050, transformer(q):0.517 | Acc=0.6813, MacroF1=0.6658, QWK=0.6200 |
| racepp | classification | 5 | bilstm(qoc):0.028, bilstm_attn(qoc):0.023, qdp_transformer(qoc):0.501, tfidf_logreg(qoc):0.273, transformer(qoc):0.175 | Acc=0.8931, MacroF1=0.8902, QWK=0.8518 |
| racepp | ordinal | 6 | bilstm_attn(q):0.089, bilstm_attn(qo):0.016, bilstm_attn(qoc):0.113, ms_attn_net(qoc):0.039, qdp_transformer(qoc):0.522, transformer(qoc):0.220 | Acc=0.8607, MacroF1=0.8581, QWK=0.8221 |

