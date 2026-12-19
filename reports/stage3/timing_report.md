# Timing pilot (stage3_pilot)

Environment: Python 3.10.11, Windows-10-10.0.22621-SP0, 8 CPUs. Pilot design: 12 sites, 19728 + 2208 h (training + validation). No error measure is computed (D46, D47).

## Measured wall time per job (s)

| model | h = 1 | h = 6 | h = 24 |
|---|---|---|---|
| arima | 975.6 | 26.0 | 24.4 |
| arlrx__linear | 300.6 | 290.1 | 428.1 |
| arlrx__linear_aug |  | 327.0 |  |
| arlrx__struct_linear |  | 322.2 |  |
| arlrx__struct_linear_aug |  | 338.3 |  |
| arlrx__structural |  | 283.3 |  |
| arlrx__structural_aug |  | 299.3 |  |
| elastic_net | 134.2 | 242.3 | 233.1 |
| kang__xgboost+lstm |  | 0.5 |  |
| lightgbm | 166.6 | 155.0 | 257.8 |
| linear_regression | 10.5 | 10.5 | 9.8 |
| persistence | 0.3 | 0.3 | 0.3 |
| prophet | 527.2 | 555.7 | 698.1 |
| ridge | 16.2 | 16.6 | 15.1 |
| seasonal_naive_24 | 1.5 | 1.5 | 1.3 |
| xgboost | 277.1 | 255.5 | 323.9 |
| lstm (capped): 3 epochs run, best 1, 324.1 s/epoch | | 1296.2 | |
| cnn_lstm (capped): 3 epochs run, best 1, 511.0 s/epoch | | 2044.2 | |
| lstm (early stopping): 8 epochs run, best 1, 136.8 s/epoch | | 1231.1 | |
| cnn_lstm (early stopping): 8 epochs run, best 1, 217.8 s/epoch | | 1960.1 | |

## Maximal plan (hours on this machine, safety factor 1.25)

| model | hours |
|---|---|
| cnn_lstm | 60.5 |
| lstm | 38.0 |
| arlrx__struct_linear_aug | 20.4 |
| arlrx__linear_aug | 19.7 |
| arlrx__struct_linear | 19.4 |
| arlrx__structural_aug | 18.0 |
| arlrx__linear | 17.5 |
| arlrx__structural | 17.1 |
| xgboost | 14.7 |
| lightgbm | 9.9 |
| prophet | 6.1 |
| arima | 3.5 |
| elastic_net | 2.1 |
| ridge | 0.2 |
| linear_regression | 0.1 |
| seasonal_naive_24 | 0.0 |
| kang__xgboost+lstm | 0.0 |
| persistence | 0.0 |

Total: 247.1 h; by dataset: bj12 169.1 h, five-Chengdu 29.2 h, five-Guangzhou 19.5 h, five-Shanghai 29.2 h; predictions on disk about 3.05 GB.
