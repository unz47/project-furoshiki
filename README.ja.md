# Project Furoshiki 風呂敷

**巨大なMoEモデルを「使う言語」を守ったまま圧縮するツールキット。**
1兆パラメータのモデルを、手元のマシンに持ち帰れるサイズまで包みます。

> 状態: **v0.1.0（プレアルファ）**。ツール一式が、小さなランダム重みのErgoと実際のllama.cppで端から端まで動作します（CI: `e2e`）。
> 圧縮済みのErgoはまだ公開していません。「実測」と書いていない数字はすべて見積もりです。
> 手順書: [docs/RUNBOOK.ja.md](docs/RUNBOOK.ja.md)

## なぜ作るのか

Ergo・DeepSeek・GLMなどの巨大MoEをコミュニティが圧縮するとき、どのエキスパートを削り、どう量子化するかは、主に英語の校正データで決められています。その結果、英語は保たれても他の言語は静かに壊れます。実際、多言語文書をまったく含まない校正データで剪定した公開済みのErgoでは、英語以外のテキストで平均KLが **2.91**、top-1一致率が **42%** と報告されています（英語側は0.39／81%）。

Furoshikiは、対象言語を最初から入力として扱います。

- ルーティング統計を **ドメイン別**（`ja`・`code`・`en`…）に集計し、混ぜない
- 剪定計画では、**各層で各ドメインの重要エキスパートを必ず残す**。日本語が多数決で負けないようにするため
- 品質ゲートも **ドメイン別** に、元モデルとのKLとtop-1一致率で判定する

最初のターゲットは **Amazon Ergo 1.0**（総1.1T／稼働55B、63 MoE層×256エキスパート）の日本語版で、目標は **RAM約200GBのマシン** で動かすことです。

## Ergo向けの計画ティア（見積もり）

| ティア | 残すエキスパート | サイズ | 想定マシン | デコード上限 @90GB/s* |
|---|---|---|---|---|
| `furoshiki-ja-s` | 9,000 / 16,128 | 183 GB | RAM 200GB・GPUなし・64Kコンテキスト | 3.3 tok/s（非エキスパートをGPUに置けば10） |
| `furoshiki-ja-m` | 10,600 / 16,128 | 211 GB | RAM 200GB＋VRAM 32GB・128K | 約10 tok/s |
| `furoshiki-ja-hc` | 全16,128 | NVMeに339 GB | RAM 200GBでエキスパートの約51%を常駐 | キャッシュヒット率次第 |
| `furoshiki-ja-s-uniform` | 142×63 = 8,946 | 180 GB | Sと同じ。**標準のllama.cppで読み込める** | Sと同じ |
| `furoshiki-ja-m-uniform` | 168×63 = 10,584 | 210 GB | Mと同じ。**標準のllama.cppで読み込める** | Mと同じ |

SとMは最初と最後の層を守るために層ごとのエキスパート数が異なり、層別の数に対応したローダーが必要です。`-uniform` 版は今のllama.cppでそのまま動きます。

\* `furoshiki budget` で出したメモリ帯域の理論上限で、ベンチマークではありません。サイズモデルから分かったこととして、1トークンあたり約27GB読む重みのうち **約18GBはエキスパート以外**（アテンション、共有エキスパート、26万語彙の出力ヘッド）です。RAM帯域が律速のマシンでは、エキスパートの精度を1bit上げるより、これらを小さなGPUにでも載せるほうが効きます。

アーキテクチャの細部はtransformersとllama.cppのErgo実装で確認済みで、サイズモデルは公開されているBF16版とMXFP4版のサイズを0.05%以内で再現します（`tests/test_budget.py`、`docs/design.md`）。

## 使い方

```bash
pip install -e ".[dev]"

furoshiki arch ergo-1.0                       # バイトがどこに使われているか
furoshiki budget recipes/ergo/furoshiki-ja-s.yaml --ram 200 --ctx 65536 --bandwidth 90

# フェーズ0: 元のErgoは日本語でどれくらい使えるか（Bedrock）
export AWS_BEARER_TOKEN_BEDROCK=...
furoshiki smoke --profile bedrock-ergo --out runs/bedrock/smoke.json

# 圧縮版（llama-server）と比較
furoshiki smoke --profile local-llamacpp --out runs/s-v0/smoke.json
furoshiki compare runs/bedrock/smoke.json runs/s-v0/smoke.json

# 元モデルとのKL・top-1一致率（ドメイン別）
furoshiki kld --model furoshiki-ja-s.gguf --text eval-ja.txt --base-logits base-ja.kld
```

## ロードマップ

[docs/ROADMAP.md](docs/ROADMAP.md) を参照してください。

## ライセンス

コードはMITです。モデルの派生物は元モデルのライセンスに従います。Ergoの場合は **Amazon Ergo Open-Weights License** とその利用規約（AUP）で、重みを再配布するときは同梱が必要です。ベンチマークや校正用のデータは再配布しません。
