# Results on ml-1m (test)

992 users, averages over 5 seeds. Columns: share of training ratings replaced by a wrong one.

## Uniform noise

### NDCG@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.2054 | 0.2054 | 0.2054 | 0.2054 |
| Popularity (positive) | 0.2239 | 0.2239 | 0.2224 | 0.2213 |
| Item-Based | 0.2359 | 0.2363 | 0.2329 | 0.2277 |
| MF, squared loss | 0.1708 | 0.1549 | 0.1458 | 0.1296 |
| Huber MF, one δ | 0.1667 | 0.1617 | 0.1616 | 0.1517 |
| Adaptive Huber MF | 0.1642 | 0.1631 | 0.1609 | 0.1533 |

### NDCG@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1964 | 0.1964 | 0.1964 | 0.1964 |
| Popularity (positive) | 0.2082 | 0.2085 | 0.2078 | 0.2069 |
| Item-Based | 0.2211 | 0.2209 | 0.2179 | 0.2122 |
| MF, squared loss | 0.1583 | 0.1443 | 0.1349 | 0.1177 |
| Huber MF, one δ | 0.1555 | 0.1516 | 0.1492 | 0.1392 |
| Adaptive Huber MF | 0.1532 | 0.1516 | 0.1499 | 0.1411 |

### NDCG@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1858 | 0.1858 | 0.1858 | 0.1858 |
| Popularity (positive) | 0.1950 | 0.1952 | 0.1950 | 0.1949 |
| Item-Based | 0.2075 | 0.2068 | 0.2049 | 0.2008 |
| MF, squared loss | 0.1470 | 0.1345 | 0.1256 | 0.1100 |
| Huber MF, one δ | 0.1457 | 0.1419 | 0.1399 | 0.1312 |
| Adaptive Huber MF | 0.1453 | 0.1428 | 0.1409 | 0.1326 |

### Recall@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0260 | 0.0260 | 0.0260 | 0.0260 |
| Popularity (positive) | 0.0319 | 0.0319 | 0.0311 | 0.0307 |
| Item-Based | 0.0328 | 0.0332 | 0.0323 | 0.0320 |
| MF, squared loss | 0.0275 | 0.0239 | 0.0219 | 0.0198 |
| Huber MF, one δ | 0.0255 | 0.0242 | 0.0238 | 0.0239 |
| Adaptive Huber MF | 0.0248 | 0.0245 | 0.0241 | 0.0228 |

### Recall@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0500 | 0.0500 | 0.0500 | 0.0500 |
| Popularity (positive) | 0.0554 | 0.0554 | 0.0550 | 0.0547 |
| Item-Based | 0.0562 | 0.0565 | 0.0558 | 0.0539 |
| MF, squared loss | 0.0460 | 0.0417 | 0.0370 | 0.0325 |
| Huber MF, one δ | 0.0449 | 0.0446 | 0.0434 | 0.0395 |
| Adaptive Huber MF | 0.0439 | 0.0435 | 0.0440 | 0.0400 |

### Recall@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0859 | 0.0859 | 0.0859 | 0.0859 |
| Popularity (positive) | 0.0899 | 0.0902 | 0.0902 | 0.0905 |
| Item-Based | 0.0954 | 0.0948 | 0.0941 | 0.0921 |
| MF, squared loss | 0.0743 | 0.0687 | 0.0629 | 0.0538 |
| Huber MF, one δ | 0.0760 | 0.0735 | 0.0725 | 0.0678 |
| Adaptive Huber MF | 0.0765 | 0.0746 | 0.0740 | 0.0683 |

### Precision@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1944 | 0.1944 | 0.1944 | 0.1944 |
| Popularity (positive) | 0.2153 | 0.2152 | 0.2133 | 0.2126 |
| Item-Based | 0.2218 | 0.2226 | 0.2198 | 0.2159 |
| MF, squared loss | 0.1598 | 0.1458 | 0.1374 | 0.1227 |
| Huber MF, one δ | 0.1579 | 0.1532 | 0.1522 | 0.1433 |
| Adaptive Huber MF | 0.1565 | 0.1549 | 0.1529 | 0.1446 |

### Precision@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1819 | 0.1819 | 0.1819 | 0.1819 |
| Popularity (positive) | 0.1910 | 0.1915 | 0.1909 | 0.1903 |
| Item-Based | 0.2016 | 0.2014 | 0.1987 | 0.1942 |
| MF, squared loss | 0.1407 | 0.1294 | 0.1211 | 0.1049 |
| Huber MF, one δ | 0.1405 | 0.1371 | 0.1339 | 0.1247 |
| Adaptive Huber MF | 0.1392 | 0.1368 | 0.1357 | 0.1264 |

### Precision@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1598 | 0.1598 | 0.1598 | 0.1598 |
| Popularity (positive) | 0.1661 | 0.1663 | 0.1664 | 0.1666 |
| Item-Based | 0.1760 | 0.1754 | 0.1741 | 0.1717 |
| MF, squared loss | 0.1194 | 0.1100 | 0.1033 | 0.0906 |
| Huber MF, one δ | 0.1199 | 0.1172 | 0.1153 | 0.1080 |
| Adaptive Huber MF | 0.1207 | 0.1176 | 0.1167 | 0.1093 |

### RMSE (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Item-Based | 1.163 | 1.137 | 1.118 | 1.091 |
| MF, squared loss | 0.902 | 0.908 | 0.917 | 0.942 |
| Huber MF, one δ | 0.916 | 0.917 | 0.918 | 0.925 |
| Adaptive Huber MF | 0.920 | 0.919 | 0.920 | 0.925 |

### MAE (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Item-Based | 0.901 | 0.882 | 0.869 | 0.857 |
| MF, squared loss | 0.706 | 0.715 | 0.726 | 0.756 |
| Huber MF, one δ | 0.709 | 0.712 | 0.716 | 0.728 |
| Adaptive Huber MF | 0.711 | 0.713 | 0.717 | 0.728 |

### Relative loss of NDCG@10 (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0% | 0.0% | 0.0% | 0.0% |
| Popularity (positive) | 0.0% | -0.2% | 0.2% | 0.6% |
| Item-Based | 0.0% | 0.1% | 1.4% | 4.0% |
| MF, squared loss | 0.0% | 8.8% | 14.8% | 25.6% |
| Huber MF, one δ | 0.0% | 2.5% | 4.0% | 10.5% |
| Adaptive Huber MF | 0.0% | 1.0% | 2.1% | 7.9% |

## Noise concentrated on some movies

### NDCG@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.2054 | 0.2054 | 0.2054 | 0.2054 |
| Popularity (positive) | 0.2239 | 0.2228 | 0.2174 | 0.2074 |
| Item-Based | 0.2359 | 0.2320 | 0.2205 | 0.2121 |
| MF, squared loss | 0.1708 | 0.1547 | 0.1453 | 0.1375 |
| Huber MF, one δ | 0.1667 | 0.1618 | 0.1518 | 0.1451 |
| Adaptive Huber MF | 0.1642 | 0.1610 | 0.1517 | 0.1461 |

### NDCG@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1964 | 0.1964 | 0.1964 | 0.1964 |
| Popularity (positive) | 0.2082 | 0.2071 | 0.2031 | 0.1944 |
| Item-Based | 0.2211 | 0.2170 | 0.2098 | 0.1994 |
| MF, squared loss | 0.1583 | 0.1420 | 0.1336 | 0.1268 |
| Huber MF, one δ | 0.1555 | 0.1507 | 0.1425 | 0.1341 |
| Adaptive Huber MF | 0.1532 | 0.1508 | 0.1412 | 0.1348 |

### NDCG@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1858 | 0.1858 | 0.1858 | 0.1858 |
| Popularity (positive) | 0.1950 | 0.1954 | 0.1923 | 0.1850 |
| Item-Based | 0.2075 | 0.2037 | 0.1982 | 0.1892 |
| MF, squared loss | 0.1470 | 0.1326 | 0.1246 | 0.1187 |
| Huber MF, one δ | 0.1457 | 0.1415 | 0.1335 | 0.1245 |
| Adaptive Huber MF | 0.1453 | 0.1414 | 0.1330 | 0.1256 |

### Recall@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0260 | 0.0260 | 0.0260 | 0.0260 |
| Popularity (positive) | 0.0319 | 0.0312 | 0.0304 | 0.0289 |
| Item-Based | 0.0328 | 0.0334 | 0.0313 | 0.0290 |
| MF, squared loss | 0.0275 | 0.0238 | 0.0217 | 0.0199 |
| Huber MF, one δ | 0.0255 | 0.0246 | 0.0231 | 0.0216 |
| Adaptive Huber MF | 0.0248 | 0.0241 | 0.0235 | 0.0214 |

### Recall@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0500 | 0.0500 | 0.0500 | 0.0500 |
| Popularity (positive) | 0.0554 | 0.0540 | 0.0527 | 0.0498 |
| Item-Based | 0.0562 | 0.0551 | 0.0543 | 0.0506 |
| MF, squared loss | 0.0460 | 0.0395 | 0.0368 | 0.0349 |
| Huber MF, one δ | 0.0449 | 0.0440 | 0.0412 | 0.0377 |
| Adaptive Huber MF | 0.0439 | 0.0437 | 0.0402 | 0.0380 |

### Recall@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0859 | 0.0859 | 0.0859 | 0.0859 |
| Popularity (positive) | 0.0899 | 0.0915 | 0.0897 | 0.0863 |
| Item-Based | 0.0954 | 0.0930 | 0.0911 | 0.0863 |
| MF, squared loss | 0.0743 | 0.0666 | 0.0615 | 0.0588 |
| Huber MF, one δ | 0.0760 | 0.0741 | 0.0683 | 0.0618 |
| Adaptive Huber MF | 0.0765 | 0.0733 | 0.0676 | 0.0623 |

### Precision@5 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1944 | 0.1944 | 0.1944 | 0.1944 |
| Popularity (positive) | 0.2153 | 0.2131 | 0.2087 | 0.1992 |
| Item-Based | 0.2218 | 0.2215 | 0.2114 | 0.2016 |
| MF, squared loss | 0.1598 | 0.1465 | 0.1367 | 0.1293 |
| Huber MF, one δ | 0.1579 | 0.1546 | 0.1438 | 0.1362 |
| Adaptive Huber MF | 0.1565 | 0.1535 | 0.1441 | 0.1374 |

### Precision@10 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1819 | 0.1819 | 0.1819 | 0.1819 |
| Popularity (positive) | 0.1910 | 0.1898 | 0.1874 | 0.1801 |
| Item-Based | 0.2016 | 0.1997 | 0.1949 | 0.1833 |
| MF, squared loss | 0.1407 | 0.1272 | 0.1194 | 0.1135 |
| Huber MF, one δ | 0.1405 | 0.1368 | 0.1292 | 0.1200 |
| Adaptive Huber MF | 0.1392 | 0.1373 | 0.1275 | 0.1205 |

### Precision@20 (higher is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.1598 | 0.1598 | 0.1598 | 0.1598 |
| Popularity (positive) | 0.1661 | 0.1663 | 0.1650 | 0.1599 |
| Item-Based | 0.1760 | 0.1740 | 0.1713 | 0.1632 |
| MF, squared loss | 0.1194 | 0.1087 | 0.1023 | 0.0980 |
| Huber MF, one δ | 0.1199 | 0.1171 | 0.1105 | 0.1021 |
| Adaptive Huber MF | 0.1207 | 0.1172 | 0.1102 | 0.1033 |

### RMSE (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Item-Based | 1.163 | 1.141 | 1.125 | 1.104 |
| MF, squared loss | 0.902 | 0.910 | 0.922 | 0.963 |
| Huber MF, one δ | 0.916 | 0.917 | 0.919 | 0.941 |
| Adaptive Huber MF | 0.920 | 0.920 | 0.921 | 0.941 |

### MAE (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Item-Based | 0.901 | 0.884 | 0.872 | 0.863 |
| MF, squared loss | 0.706 | 0.717 | 0.731 | 0.770 |
| Huber MF, one δ | 0.709 | 0.712 | 0.718 | 0.746 |
| Adaptive Huber MF | 0.711 | 0.714 | 0.718 | 0.745 |

### Relative loss of NDCG@10 (lower is better)

| Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| Popularity (count) | 0.0% | 0.0% | 0.0% | 0.0% |
| Popularity (positive) | 0.0% | 0.5% | 2.4% | 6.6% |
| Item-Based | 0.0% | 1.8% | 5.1% | 9.8% |
| MF, squared loss | 0.0% | 10.3% | 15.6% | 19.9% |
| Huber MF, one δ | 0.0% | 3.1% | 8.4% | 13.7% |
| Adaptive Huber MF | 0.0% | 1.6% | 7.8% | 12.0% |

## Paired bootstrap on NDCG@10 (95% interval)
If the interval contains 0, we cannot tell which model is better.

| Noise | Rate | Comparison | Difference | 95% interval | Conclusion |
| --- | --- | --- | --- | --- | --- |
| No noise | 0% | Huber MF, one δ − MF, squared loss | -0.0028 | -0.0060 to +0.0004 | cannot tell |
| No noise | 0% | Adaptive Huber MF − MF, squared loss | -0.0051 | -0.0086 to -0.0015 | second is better |
| No noise | 0% | Adaptive Huber MF − Huber MF, one δ | -0.0023 | -0.0042 to -0.0003 | second is better |
| Uniform noise | 5% | Huber MF, one δ − MF, squared loss | +0.0073 | +0.0041 to +0.0105 | first is better |
| Uniform noise | 5% | Adaptive Huber MF − MF, squared loss | +0.0073 | +0.0039 to +0.0107 | first is better |
| Uniform noise | 5% | Adaptive Huber MF − Huber MF, one δ | +0.0000 | -0.0017 to +0.0018 | cannot tell |
| Uniform noise | 10% | Huber MF, one δ − MF, squared loss | +0.0144 | +0.0109 to +0.0179 | first is better |
| Uniform noise | 10% | Adaptive Huber MF − MF, squared loss | +0.0151 | +0.0115 to +0.0186 | first is better |
| Uniform noise | 10% | Adaptive Huber MF − Huber MF, one δ | +0.0007 | -0.0010 to +0.0024 | cannot tell |
| Uniform noise | 20% | Huber MF, one δ − MF, squared loss | +0.0215 | +0.0177 to +0.0253 | first is better |
| Uniform noise | 20% | Adaptive Huber MF − MF, squared loss | +0.0234 | +0.0194 to +0.0274 | first is better |
| Uniform noise | 20% | Adaptive Huber MF − Huber MF, one δ | +0.0019 | +0.0007 to +0.0032 | first is better |
| Noise concentrated on some movies | 5% | Huber MF, one δ − MF, squared loss | +0.0087 | +0.0055 to +0.0120 | first is better |
| Noise concentrated on some movies | 5% | Adaptive Huber MF − MF, squared loss | +0.0088 | +0.0054 to +0.0123 | first is better |
| Noise concentrated on some movies | 5% | Adaptive Huber MF − Huber MF, one δ | +0.0001 | -0.0016 to +0.0018 | cannot tell |
| Noise concentrated on some movies | 10% | Huber MF, one δ − MF, squared loss | +0.0088 | +0.0058 to +0.0120 | first is better |
| Noise concentrated on some movies | 10% | Adaptive Huber MF − MF, squared loss | +0.0076 | +0.0045 to +0.0107 | first is better |
| Noise concentrated on some movies | 10% | Adaptive Huber MF − Huber MF, one δ | -0.0013 | -0.0028 to +0.0002 | cannot tell |
| Noise concentrated on some movies | 20% | Huber MF, one δ − MF, squared loss | +0.0073 | +0.0045 to +0.0101 | first is better |
| Noise concentrated on some movies | 20% | Adaptive Huber MF − MF, squared loss | +0.0080 | +0.0051 to +0.0108 | first is better |
| Noise concentrated on some movies | 20% | Adaptive Huber MF − Huber MF, one δ | +0.0007 | -0.0004 to +0.0018 | cannot tell |
