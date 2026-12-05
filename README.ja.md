# Project Furoshiki 風呂敷

**巨大なMoEモデルを「実際の使い道」に合わせて圧縮するツールキット。**
1兆パラメータのモデルを、手元のマシンに持ち帰れるサイズまで包みます。

最初のターゲットは、**Amazon Ergo 1.0 を日本語で指示するコーディングエージェントとして、エージェント評価に合格する範囲でできるだけ小さくすること**です。サイズは先に決めず、合格する最小のモデルを探索します。

> 状態: **v0.2.0（プレアルファ）**。ツール一式が、小さなランダム重みのErgoと実際のllama.cppで端から端まで動作します（CI: `e2e`）。
> 圧縮済みのErgoはまだ公開していません。「実測」と書いていない数字はすべて見積もりです。
> 手順書: [docs/RUNBOOK.ja.md](docs/RUNBOOK.ja.md)

## なぜ作るのか

Ergo・DeepSeek・GLMなどの巨大MoEをコミュニティが圧縮するとき、どのエキスパートを削り、どう量子化するかは、主に英語の校正データで決められています。その結果、英語は保たれても他の言語は静かに壊れます。実際、多言語文書をまったく含まない校正データで剪定した公開済みのErgoでは、英語以外のテキストで平均KLが **2.91**、top-1一致率が **42%** と報告されています（英語側は0.39／81%）。

Furoshikiは、対象言語を最初から入力として扱います。

- ルーティング統計を **ドメイン別**（`ja`・`code`・`en`…）に集計し、混ぜない
- 剪定計画では、**各層で各ドメインの重要エキスパートを必ず残す**。日本語が多数決で負けないようにするため
- 品質ゲートも **ドメイン別** に、元モデルとのKLとtop-1一致率で判定する

最初のターゲットは **Amazon Ergo 1.0**（総1.1T／稼働55B、63 MoE層×256エキスパート）の日本語版で、目標は **RAM約200GBのマシン** で動かすことです。

## サイズのラダー（見積もり）

`furoshiki fit --ladder ...` が目標サイズからレシピを作ります。削る順序は「エキスパート剪定50%まで → upを1.75bit → 非エキスパート縮小 → 全面1.75bit → 1.5bit台」。エージェント評価に合格した最小の段を公開します（二分探索で約4回のビルド）。

| 段 | エキスパート/層 | サイズ | 方針 |
|---|---|---|---|
| `agent-200gb` | 159 | 200 GB | P0 剪定＋約2bit |
| `agent-150gb` | 122 | 149 GB | P1 upを1.75bit |
| `agent-113gb` | 90 | 112 GB | P2 アテンション等も縮小 |
| `agent-090gb` | 76 | 89 GB | P3 エキスパート全面1.75bit |
| `agent-064gb` | 53 | 63 GB | P4 極端（壊れる想定） |

全段は `recipes/ergo/ladder/` にあり、全層同数なので標準のllama.cppで動きます。

### 以前の固定ティア（見積もり）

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

# フェーズ0: 元のErgoはエージェントとしてどれくらい使えるか（Bedrock）
read -s AWS_BEARER_TOKEN_BEDROCK && export AWS_BEARER_TOKEN_BEDROCK
furoshiki agent --profile bedrock-ergo --repeats 3 --out runs/bedrock/agent.json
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
