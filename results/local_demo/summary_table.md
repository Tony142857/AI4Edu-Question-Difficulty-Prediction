# 实验结果汇总

### dtqdc · regression
| 模型 | 输入 | Seeds | RMSE↓ | MAE↓ | Pearson↑ | Spearman↑ | R²↑ | Level-MacroF1↑ |
|---|---|---|---|---|---|---|---|---|
| bilstm_attn | qo | 1 | 0.1277 | 0.0976 | 0.5470 | 0.5750 | 0.2969 | 0.2486 |

### qdiff · classification
| 模型 | 输入 | Seeds | Acc↑ | MacroF1↑ | QWK↑ | Ord-MAE↓ | Score-MAE↓ |
|---|---|---|---|---|---|---|---|
| bilstm_attn | q | 1 | 0.6696 | 0.6473 | 0.5411 | 0.4035 | 0.2213 |

### qdiff · ordinal
| 模型 | 输入 | Seeds | Acc↑ | MacroF1↑ | QWK↑ | Ord-MAE↓ | Score-MAE↓ |
|---|---|---|---|---|---|---|---|
| bilstm_attn | q | 1 | 0.6287 | 0.6047 | 0.5042 | 0.4474 | 0.2319 |

