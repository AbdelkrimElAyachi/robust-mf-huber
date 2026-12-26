# Results on ml-1m (validation)

492 users, averages over 5 seeds. Columns: share of training ratings replaced by a wrong one.

## Uniform noise

### NDCG@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1208 | 0.1208 | 0.1208 | 0.1208 |
| Popularity (positive) | 0.1306 | 0.1300 | 0.1294 | 0.1294 |
| Item-Based | 0.1414 | 0.1406 | 0.1412 | 0.1362 |
| MF, squared loss | 0.0986 | 0.0886 | 0.0822 | 0.0739 |
| Huber MF, one δ | 0.0964 | 0.0957 | 0.0924 | 0.0869 |
| Adaptive Huber MF | 0.0975 | 0.0961 | 0.0928 | 0.0882 |

### NDCG@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1182 | 0.1182 | 0.1182 | 0.1182 |
| Popularity (positive) | 0.1261 | 0.1257 | 0.1252 | 0.1251 |
| Item-Based | 0.1374 | 0.1345 | 0.1331 | 0.1292 |
| MF, squared loss | 0.0946 | 0.0853 | 0.0787 | 0.0701 |
| Huber MF, one δ | 0.0946 | 0.0913 | 0.0887 | 0.0834 |
| Adaptive Huber MF | 0.0942 | 0.0931 | 0.0893 | 0.0842 |

### NDCG@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1175 | 0.1175 | 0.1175 | 0.1175 |
| Popularity (positive) | 0.1233 | 0.1232 | 0.1234 | 0.1233 |
| Item-Based | 0.1338 | 0.1317 | 0.1314 | 0.1276 |
| MF, squared loss | 0.0930 | 0.0854 | 0.0776 | 0.0692 |
| Huber MF, one δ | 0.0942 | 0.0915 | 0.0883 | 0.0831 |
| Adaptive Huber MF | 0.0945 | 0.0922 | 0.0888 | 0.0836 |

### Recall@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0253 | 0.0253 | 0.0253 | 0.0253 |
| Popularity (positive) | 0.0278 | 0.0274 | 0.0267 | 0.0259 |
| Item-Based | 0.0265 | 0.0279 | 0.0296 | 0.0269 |
| MF, squared loss | 0.0269 | 0.0232 | 0.0213 | 0.0163 |
| Huber MF, one δ | 0.0247 | 0.0244 | 0.0237 | 0.0230 |
| Adaptive Huber MF | 0.0269 | 0.0248 | 0.0244 | 0.0225 |

### Recall@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0443 | 0.0443 | 0.0443 | 0.0443 |
| Popularity (positive) | 0.0477 | 0.0476 | 0.0473 | 0.0472 |
| Item-Based | 0.0539 | 0.0516 | 0.0494 | 0.0471 |
| MF, squared loss | 0.0447 | 0.0407 | 0.0370 | 0.0296 |
| Huber MF, one δ | 0.0478 | 0.0434 | 0.0423 | 0.0387 |
| Adaptive Huber MF | 0.0476 | 0.0460 | 0.0426 | 0.0390 |

### Recall@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0784 | 0.0784 | 0.0784 | 0.0784 |
| Popularity (positive) | 0.0837 | 0.0839 | 0.0846 | 0.0843 |
| Item-Based | 0.0865 | 0.0861 | 0.0874 | 0.0839 |
| MF, squared loss | 0.0746 | 0.0661 | 0.0572 | 0.0512 |
| Huber MF, one δ | 0.0775 | 0.0727 | 0.0689 | 0.0646 |
| Adaptive Huber MF | 0.0776 | 0.0731 | 0.0694 | 0.0636 |

### Precision@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1102 | 0.1102 | 0.1102 | 0.1102 |
| Popularity (positive) | 0.1224 | 0.1218 | 0.1211 | 0.1212 |
| Item-Based | 0.1358 | 0.1358 | 0.1364 | 0.1316 |
| MF, squared loss | 0.0907 | 0.0817 | 0.0757 | 0.0673 |
| Huber MF, one δ | 0.0898 | 0.0892 | 0.0867 | 0.0811 |
| Adaptive Huber MF | 0.0894 | 0.0889 | 0.0863 | 0.0831 |

### Precision@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1049 | 0.1049 | 0.1049 | 0.1049 |
| Popularity (positive) | 0.1136 | 0.1130 | 0.1126 | 0.1122 |
| Item-Based | 0.1230 | 0.1208 | 0.1198 | 0.1170 |
| MF, squared loss | 0.0797 | 0.0720 | 0.0667 | 0.0594 |
| Huber MF, one δ | 0.0805 | 0.0778 | 0.0761 | 0.0718 |
| Adaptive Huber MF | 0.0789 | 0.0785 | 0.0762 | 0.0726 |

### Precision@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0936 | 0.0936 | 0.0936 | 0.0936 |
| Popularity (positive) | 0.0977 | 0.0976 | 0.0978 | 0.0976 |
| Item-Based | 0.1068 | 0.1054 | 0.1051 | 0.1030 |
| MF, squared loss | 0.0661 | 0.0625 | 0.0579 | 0.0508 |
| Huber MF, one δ | 0.0686 | 0.0670 | 0.0653 | 0.0615 |
| Adaptive Huber MF | 0.0679 | 0.0668 | 0.0652 | 0.0625 |

### RMSE (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Item-Based | 1.136 | 1.117 | 1.101 | 1.076 |
| MF, squared loss | 0.868 | 0.878 | 0.891 | 0.927 |
| Huber MF, one δ | 0.880 | 0.882 | 0.885 | 0.898 |
| Adaptive Huber MF | 0.885 | 0.886 | 0.887 | 0.898 |

### MAE (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Item-Based | 0.881 | 0.866 | 0.857 | 0.846 |
| MF, squared loss | 0.681 | 0.693 | 0.708 | 0.745 |
| Huber MF, one δ | 0.682 | 0.687 | 0.692 | 0.709 |
| Adaptive Huber MF | 0.686 | 0.689 | 0.693 | 0.709 |

### Relative loss of NDCG@10 (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0% | 0.0% | 0.0% | 0.0% |
| Popularity (positive) | 0.0% | 0.4% | 0.7% | 0.8% |
| Item-Based | 0.0% | 2.2% | 3.1% | 6.0% |
| MF, squared loss | 0.0% | 9.7% | 16.8% | 25.8% |
| Huber MF, one δ | 0.0% | 3.4% | 6.2% | 11.8% |
| Adaptive Huber MF | 0.0% | 1.2% | 5.2% | 10.6% |

## Noise concentrated on some movies

### NDCG@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1208 | 0.1208 | 0.1208 | 0.1208 |
| Popularity (positive) | 0.1306 | 0.1287 | 0.1259 | 0.1204 |
| Item-Based | 0.1414 | 0.1380 | 0.1314 | 0.1295 |
| MF, squared loss | 0.0986 | 0.0885 | 0.0823 | 0.0773 |
| Huber MF, one δ | 0.0964 | 0.0943 | 0.0917 | 0.0858 |
| Adaptive Huber MF | 0.0975 | 0.0955 | 0.0923 | 0.0874 |

### NDCG@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1182 | 0.1182 | 0.1182 | 0.1182 |
| Popularity (positive) | 0.1261 | 0.1247 | 0.1222 | 0.1158 |
| Item-Based | 0.1374 | 0.1329 | 0.1289 | 0.1229 |
| MF, squared loss | 0.0946 | 0.0843 | 0.0779 | 0.0727 |
| Huber MF, one δ | 0.0946 | 0.0902 | 0.0860 | 0.0808 |
| Adaptive Huber MF | 0.0942 | 0.0918 | 0.0861 | 0.0811 |

### NDCG@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1175 | 0.1175 | 0.1175 | 0.1175 |
| Popularity (positive) | 0.1233 | 0.1231 | 0.1213 | 0.1183 |
| Item-Based | 0.1338 | 0.1306 | 0.1265 | 0.1217 |
| MF, squared loss | 0.0930 | 0.0844 | 0.0772 | 0.0722 |
| Huber MF, one δ | 0.0942 | 0.0911 | 0.0847 | 0.0781 |
| Adaptive Huber MF | 0.0945 | 0.0909 | 0.0847 | 0.0781 |

### Recall@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0253 | 0.0253 | 0.0253 | 0.0253 |
| Popularity (positive) | 0.0278 | 0.0263 | 0.0260 | 0.0240 |
| Item-Based | 0.0265 | 0.0296 | 0.0246 | 0.0247 |
| MF, squared loss | 0.0269 | 0.0220 | 0.0202 | 0.0183 |
| Huber MF, one δ | 0.0247 | 0.0242 | 0.0227 | 0.0205 |
| Adaptive Huber MF | 0.0269 | 0.0256 | 0.0232 | 0.0225 |

### Recall@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0443 | 0.0443 | 0.0443 | 0.0443 |
| Popularity (positive) | 0.0477 | 0.0475 | 0.0467 | 0.0435 |
| Item-Based | 0.0539 | 0.0509 | 0.0481 | 0.0446 |
| MF, squared loss | 0.0447 | 0.0388 | 0.0335 | 0.0304 |
| Huber MF, one δ | 0.0478 | 0.0424 | 0.0390 | 0.0353 |
| Adaptive Huber MF | 0.0476 | 0.0444 | 0.0389 | 0.0346 |

### Recall@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0784 | 0.0784 | 0.0784 | 0.0784 |
| Popularity (positive) | 0.0837 | 0.0845 | 0.0836 | 0.0848 |
| Item-Based | 0.0865 | 0.0867 | 0.0838 | 0.0784 |
| MF, squared loss | 0.0746 | 0.0672 | 0.0586 | 0.0545 |
| Huber MF, one δ | 0.0775 | 0.0742 | 0.0654 | 0.0564 |
| Adaptive Huber MF | 0.0776 | 0.0724 | 0.0645 | 0.0558 |

### Precision@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1102 | 0.1102 | 0.1102 | 0.1102 |
| Popularity (positive) | 0.1224 | 0.1207 | 0.1192 | 0.1154 |
| Item-Based | 0.1358 | 0.1341 | 0.1267 | 0.1232 |
| MF, squared loss | 0.0907 | 0.0815 | 0.0748 | 0.0717 |
| Huber MF, one δ | 0.0898 | 0.0879 | 0.0841 | 0.0786 |
| Adaptive Huber MF | 0.0894 | 0.0874 | 0.0840 | 0.0799 |

### Precision@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1049 | 0.1049 | 0.1049 | 0.1049 |
| Popularity (positive) | 0.1136 | 0.1114 | 0.1101 | 0.1044 |
| Item-Based | 0.1230 | 0.1212 | 0.1180 | 0.1102 |
| MF, squared loss | 0.0797 | 0.0710 | 0.0654 | 0.0622 |
| Huber MF, one δ | 0.0805 | 0.0766 | 0.0721 | 0.0683 |
| Adaptive Huber MF | 0.0789 | 0.0770 | 0.0715 | 0.0681 |

### Precision@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0936 | 0.0936 | 0.0936 | 0.0936 |
| Popularity (positive) | 0.0977 | 0.0973 | 0.0971 | 0.0948 |
| Item-Based | 0.1068 | 0.1057 | 0.1024 | 0.0988 |
| MF, squared loss | 0.0661 | 0.0611 | 0.0559 | 0.0536 |
| Huber MF, one δ | 0.0686 | 0.0664 | 0.0612 | 0.0574 |
| Adaptive Huber MF | 0.0679 | 0.0655 | 0.0609 | 0.0568 |

### RMSE (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Item-Based | 1.136 | 1.117 | 1.101 | 1.079 |
| MF, squared loss | 0.868 | 0.879 | 0.897 | 0.946 |
| Huber MF, one δ | 0.880 | 0.882 | 0.889 | 0.918 |
| Adaptive Huber MF | 0.885 | 0.886 | 0.891 | 0.918 |

### MAE (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Item-Based | 0.881 | 0.865 | 0.856 | 0.847 |
| MF, squared loss | 0.681 | 0.694 | 0.712 | 0.756 |
| Huber MF, one δ | 0.682 | 0.687 | 0.695 | 0.728 |
| Adaptive Huber MF | 0.686 | 0.689 | 0.696 | 0.727 |

### Relative loss of NDCG@10 (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0% | 0.0% | 0.0% | 0.0% |
| Popularity (positive) | 0.0% | 1.2% | 3.1% | 8.2% |
| Item-Based | 0.0% | 3.3% | 6.2% | 10.5% |
| MF, squared loss | 0.0% | 10.8% | 17.7% | 23.2% |
| Huber MF, one δ | 0.0% | 4.6% | 9.1% | 14.5% |
| Adaptive Huber MF | 0.0% | 2.6% | 8.6% | 14.0% |

## Paired bootstrap on NDCG@10 (95% interval)
If the interval contains 0, we cannot tell which model is better.

| Noise | Rate | Comparison | Difference | 95% interval | Conclusion |
| --- | --- | --- | --- | --- | --- |
| No noise | 0% | Huber MF, one δ − MF, squared loss | +0.0000 | -0.0037 to +0.0036 | cannot tell |
| No noise | 0% | Adaptive Huber MF − MF, squared loss | -0.0003 | -0.0044 to +0.0037 | cannot tell |
| No noise | 0% | Adaptive Huber MF − Huber MF, one δ | -0.0003 | -0.0025 to +0.0019 | cannot tell |
| Uniform noise | 5% | Huber MF, one δ − MF, squared loss | +0.0060 | +0.0020 to +0.0100 | first is better |
| Uniform noise | 5% | Adaptive Huber MF − MF, squared loss | +0.0077 | +0.0034 to +0.0121 | first is better |
| Uniform noise | 5% | Adaptive Huber MF − Huber MF, one δ | +0.0017 | -0.0003 to +0.0038 | cannot tell |
| Uniform noise | 10% | Huber MF, one δ − MF, squared loss | +0.0100 | +0.0057 to +0.0142 | first is better |
| Uniform noise | 10% | Adaptive Huber MF − MF, squared loss | +0.0106 | +0.0062 to +0.0149 | first is better |
| Uniform noise | 10% | Adaptive Huber MF − Huber MF, one δ | +0.0006 | -0.0012 to +0.0024 | cannot tell |
| Uniform noise | 20% | Huber MF, one δ − MF, squared loss | +0.0133 | +0.0089 to +0.0179 | first is better |
| Uniform noise | 20% | Adaptive Huber MF − MF, squared loss | +0.0141 | +0.0092 to +0.0192 | first is better |
| Uniform noise | 20% | Adaptive Huber MF − Huber MF, one δ | +0.0008 | -0.0008 to +0.0025 | cannot tell |
| Noise concentrated on some movies | 5% | Huber MF, one δ − MF, squared loss | +0.0059 | +0.0020 to +0.0097 | first is better |
| Noise concentrated on some movies | 5% | Adaptive Huber MF − MF, squared loss | +0.0075 | +0.0034 to +0.0117 | first is better |
| Noise concentrated on some movies | 5% | Adaptive Huber MF − Huber MF, one δ | +0.0016 | -0.0003 to +0.0035 | cannot tell |
| Noise concentrated on some movies | 10% | Huber MF, one δ − MF, squared loss | +0.0081 | +0.0043 to +0.0118 | first is better |
| Noise concentrated on some movies | 10% | Adaptive Huber MF − MF, squared loss | +0.0083 | +0.0044 to +0.0121 | first is better |
| Noise concentrated on some movies | 10% | Adaptive Huber MF − Huber MF, one δ | +0.0002 | -0.0013 to +0.0017 | cannot tell |
| Noise concentrated on some movies | 20% | Huber MF, one δ − MF, squared loss | +0.0081 | +0.0050 to +0.0114 | first is better |
| Noise concentrated on some movies | 20% | Adaptive Huber MF − MF, squared loss | +0.0084 | +0.0051 to +0.0118 | first is better |
| Noise concentrated on some movies | 20% | Adaptive Huber MF − Huber MF, one δ | +0.0003 | -0.0009 to +0.0015 | cannot tell |
