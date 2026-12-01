#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
株価分析ツール
- 株価データ取得 (yfinance)
- 移動平均線 (25日・75日)
- RSI (14日) / MACD
- ローソク足チャート + 指標の描画 (matplotlib)
- 売買シグナル表示 (ゴールデンクロス / デッドクロス)

使い方:
    python stock_analyzer.py 7203.T
    python stock_analyzer.py AAPL --period 2y
    python stock_analyzer.py 7974.T --period 1y --save chart.png

対応ティッカー例: AAPL, MSFT, 7203.T (トヨタ), 7974.T (任天堂), 9984.T (ソフトバンクG)
期間 (period): 3mo / 6mo / 1y / 2y / 5y / max など yfinance の指定に準拠
"""
import argparse
import sys

import matplotlib

matplotlib.use("Agg")  # 画面のない環境でも動くようにする
import matplotlib.pyplot as plt
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    print("yfinance が入っていません。次のコマンドで入れてください:")
    print("    pip install yfinance pandas matplotlib")
    sys.exit(1)


# ---------- データ取得 ----------
def fetch_data(ticker: str, period: str) -> pd.DataFrame:
    """株価データを取得する。失敗時は分かりやすいメッセージを出して終了する。"""
    try:
        df = yf.Ticker(ticker).history(period=period, auto_adjust=False)
    except Exception as e:
        print(f"エラー: データ取得に失敗しました ({e})")
        sys.exit(1)
    if df is None or df.empty:
        print(f"エラー: ティッカー '{ticker}' のデータが取得できませんでした。")
        print("  - ティッカーが正しいか確認してください (日本株は 7203.T のように .T が必要です)")
        print("  - ネットワーク接続を確認してください")
        sys.exit(1)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if len(df) < 80:
        print(f"注意: データが {len(df)} 件しかありません。75日移動平均の計算には期間を長めにしてください。")
    return df


# ---------- 指標計算 ----------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 移動平均
    df["MA25"] = df["Close"].rolling(25).mean()
    df["MA75"] = df["Close"].rolling(75).mean()
    # RSI (14日, Wilder方式)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    df["RSI"] = 100 - (100 / (1 + rs))
    # MACD (12, 26, 9)
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]
    # ゴールデンクロス / デッドクロス
    prev25 = df["MA25"].shift(1)
    prev75 = df["MA75"].shift(1)
    df["GC"] = (prev25 <= prev75) & (df["MA25"] > df["MA75"])
    df["DC"] = (prev25 >= prev75) & (df["MA25"] < df["MA75"])
    return df


# ---------- チャート描画 ----------
def plot_chart(df: pd.DataFrame, ticker: str, save_path: str | None) -> str:
    fig, axes = plt.subplots(
        4, 1, figsize=(13, 11), sharex=True,
        gridspec_kw={"height_ratios": [3, 1, 1, 1], "hspace": 0.08},
    )
    ax_price, ax_vol, ax_rsi, ax_macd = axes
    x = range(len(df))
    dates = df.index

    # ローソク足
    up = df["Close"] >= df["Open"]
    colors = ["#e60033" if u else "#0073bc" for u in up]  # 日本式: 上昇=赤, 下降=青
    for i, (o, h, l, c, col) in enumerate(
        zip(df["Open"], df["High"], df["Low"], df["Close"], colors)
    ):
        ax_price.plot([i, i], [l, h], color=col, linewidth=0.8)
        ax_price.add_patch(
            plt.Rectangle(
                (i - 0.35, min(o, c)), 0.7, max(abs(c - o), 0.01),
                facecolor=col, edgecolor=col,
            )
        )
    ax_price.plot(x, df["MA25"], color="#f39800", linewidth=1.1, label="MA25")
    ax_price.plot(x, df["MA75"], color="#009944", linewidth=1.1, label="MA75")
    # シグナルマーカー
    for i in df.index[df["GC"]]:
        j = df.index.get_loc(i)
        ax_price.annotate("GC", (j, df["Low"].iloc[j]), color="#e60033",
                          fontsize=9, ha="center", va="top", fontweight="bold")
    for i in df.index[df["DC"]]:
        j = df.index.get_loc(i)
        ax_price.annotate("DC", (j, df["High"].iloc[j]), color="#0073bc",
                          fontsize=9, ha="center", va="bottom", fontweight="bold")
    ax_price.set_title(f"{ticker}  Price / MA25 / MA75", fontsize=13)
    ax_price.legend(loc="upper left")
    ax_price.grid(alpha=0.3)

    # 出来高
    ax_vol.bar(x, df["Volume"], color=colors, width=0.7)
    ax_vol.set_ylabel("Volume")
    ax_vol.grid(alpha=0.3)

    # RSI
    ax_rsi.plot(x, df["RSI"], color="#7e57c2", linewidth=1.1)
    ax_rsi.axhline(70, color="#e60033", linestyle="--", linewidth=0.8)
    ax_rsi.axhline(30, color="#0073bc", linestyle="--", linewidth=0.8)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("RSI(14)")
    ax_rsi.grid(alpha=0.3)

    # MACD
    ax_macd.plot(x, df["MACD"], color="#f39800", linewidth=1.1, label="MACD")
    ax_macd.plot(x, df["MACD_SIGNAL"], color="#0073bc", linewidth=1.1, label="Signal")
    hist_colors = ["#e60033" if v >= 0 else "#0073bc" for v in df["MACD_HIST"].fillna(0)]
    ax_macd.bar(x, df["MACD_HIST"], color=hist_colors, width=0.7, alpha=0.5)
    ax_macd.legend(loc="upper left")
    ax_macd.set_ylabel("MACD")
    ax_macd.grid(alpha=0.3)

    # x軸の日付ラベル
    step = max(1, len(df) // 10)
    ticks = list(range(0, len(df), step))
    ax_macd.set_xticks(ticks)
    ax_macd.set_xticklabels([dates[i].strftime("%Y-%m-%d") for i in ticks], rotation=30, ha="left")

    fig.tight_layout()
    out = save_path or f"{ticker.replace('.', '_')}_chart.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# ---------- サマリー表示 ----------
def print_summary(df: pd.DataFrame, ticker: str) -> None:
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last
    chg = last["Close"] - prev["Close"]
    pct = chg / prev["Close"] * 100 if prev["Close"] else 0.0
    print("=" * 56)
    print(f" {ticker}  最新データ: {df.index[-1].strftime('%Y-%m-%d')}")
    print("=" * 56)
    print(f" 終値        : {last['Close']:,.2f}  ({chg:+,.2f} / {pct:+.2f}%)")
    if pd.notna(last["MA25"]):
        print(f" 25日移動平均: {last['MA25']:,.2f}")
    if pd.notna(last["MA75"]):
        print(f" 75日移動平均: {last['MA75']:,.2f}")
    if pd.notna(last["RSI"]):
        rsi_note = "（買われすぎ圏）" if last["RSI"] >= 70 else "（売られすぎ圏）" if last["RSI"] <= 30 else ""
        print(f" RSI(14)     : {last['RSI']:.1f} {rsi_note}")
    if pd.notna(last["MACD"]):
        print(f" MACD        : {last['MACD']:.2f} / Signal {last['MACD_SIGNAL']:.2f}")

    print("-" * 56)
    print(" 直近の売買シグナル (MA25 x MA75):")
    signals = []
    for idx in df.index[df["GC"]][-3:]:
        signals.append(f"  {idx.strftime('%Y-%m-%d')}  ゴールデンクロス (買いサイン)")
    for idx in df.index[df["DC"]][-3:]:
        signals.append(f"  {idx.strftime('%Y-%m-%d')}  デッドクロス (売りサイン)")
    if signals:
        print("\n".join(sorted(signals)))
    else:
        print("  直近のクロスはありません")
    # 現在のトレンド判定
    if pd.notna(last["MA25"]) and pd.notna(last["MA75"]):
        trend = "上昇トレンド (25日線が75日線の上)" if last["MA25"] > last["MA75"] else "下降トレンド (25日線が75日線の下)"
        print(f" 現在の判定  : {trend}")
    print("=" * 56)
    print(" ※ シグナルは過去データに基づく参考情報で、投資判断はご自身でお願いします。")


def main() -> None:
    parser = argparse.ArgumentParser(description="株価分析ツール")
    parser.add_argument("ticker", help="ティッカーシンボル (例: AAPL, 7203.T)")
    parser.add_argument("--period", default="1y", help="期間 (例: 6mo, 1y, 2y, 5y, max) 既定: 1y")
    parser.add_argument("--save", default=None, help="チャート画像の保存先 (既定: <ticker>_chart.png)")
    args = parser.parse_args()

    df = fetch_data(args.ticker.upper(), args.period)
    df = add_indicators(df)
    print_summary(df, args.ticker.upper())
    out = plot_chart(df, args.ticker.upper(), args.save)
    print(f" チャートを保存しました: {out}")


if __name__ == "__main__":
    main()
