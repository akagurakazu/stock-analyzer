# 株価分析ツール

yfinanceで株価データを取得し、テクニカル指標と売買シグナルを表示するPythonツールです。

## 機能
- 株価データ取得（yfinance）
- 移動平均線（25日・75日）
- RSI（14日）/ MACD
- ローソク足チャート＋指標の描画（matplotlib）
- 売買シグナル表示（ゴールデンクロス / デッドクロス）

## 使い方
```
python stock_analyzer.py 7203.T
python stock_analyzer.py AAPL --period 2y
python stock_analyzer.py 7974.T --period 1y --save chart.png
```

対応ティッカー例：AAPL, MSFT, 7203.T（トヨタ）, 7974.T（任天堂）, 9984.T（ソフトバンクG）
期間（period）：3mo / 6mo / 1y / 2y / 5y / max など yfinance の指定に準拠

## 必要ライブラリ
- yfinance
- pandas
- matplotlib
