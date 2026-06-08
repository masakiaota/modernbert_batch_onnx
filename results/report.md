# ModernBERT ONNX packed batch PoC report

## 結論

`cl-nagoya/ruri-v3-30m` を ONNX Runtime `CPUExecutionProvider` で実行し、通常 padded batch と packed batch の非 pad token 出力は最大差 `1.52588e-05` で一致した。
padding が多い batch では median latency が `454.67 ms` から `72.01 ms` になり、`6.31x` の速度差だった。

## 条件

- モデル: `cl-nagoya/ruri-v3-30m`
- 実行環境: `macOS-26.5-arm64-arm-64bit / arm64`
- provider: `CPUExecutionProvider`
- transformers: `5.10.2`
- torch: `2.12.0`
- onnxruntime: `1.26.0`
- batch size: `16`
- padded seq len: `256`
- 実 token / padded token: `638` / `4096`
- 削除した pad token: `3458` (`84.4%`)

## データ

- 文章生成モード: `diverse`
- target token lengths: `[256, 64, 56, 48, 40, 32, 28, 24, 20, 16, 14, 12, 10, 8, 6, 4]`
- actual token lengths: `[256, 64, 56, 48, 40, 32, 28, 24, 20, 16, 14, 12, 10, 8, 6, 4]`

| idx | tokens | preview |
| ---: | ---: | --- |
| 1 | 256 | 朝の会議では、検索ログの集計方法と評価指標の見直しについて短く確認した。 古い倉庫を改装した小さな書店には、地域史の棚と手書きの推薦文が並んでいた。 駅前の定食... |
| 2 | 64 | 配送センターでは、冷蔵品と常温品を別々の導線で処理して誤出荷を防いでいる。 自治体の広報文は、専門用語を減らし、申請期限と必要書類を先に示す必要がある。 料理動... |
| 3 | 56 | 工場の点検記録には、異音、温度上昇、振動、交換部品の型番が混在して書かれている。 採用面接のメモを分類する際は、スキル評価と印象評価を混同しない設計が重要である... |
| 4 | 48 | 小説の一節では、人物の台詞よりも沈黙や視線の動きが場面の緊張を作っていた。 カスタマーサクセスの記録から、導入直後につまずきやすい設定項目を洗い出す。 災害時の... |
| 5 | 40 | 社内 FAQ の検索では、表記ゆれ、略語、古い部署名を吸収できないと同じ質問が埋もれる。 庭の手入れを説明する文章では、季節、日当たり、水やりの頻度 |
| 6 | 32 | 新しい分析基盤では、欠損値の扱いを明示しないと再現性のある結果にならない。 問い合わせ対応の履歴から、返品理由を分類して製品改善の候補 |
| 7 | 28 | 金融ニュースの要約では、為替、金利、企業決算のどれが株価に効いたのかを区別する。 旅行レビューには |
| 8 | 24 | チャットボットの回答品質を測るには、正確性、簡潔さ、参照元の明示を分けて見る。 契約書レビューでは、 |
| 9 | 20 | 機械翻訳の評価では、単語の一致だけでなく、敬語、主語の省略、自然な語 |
| 10 | 16 | 議事録を要約する場合は、決定事項、保留事項、担当者、期限 |
| 11 | 14 | 研究室の発表では、仮説よりも失敗した実験条件の記録が議論 |
| 12 | 12 | ゲームのログ解析では、初心者が離脱する直前にどの |
| 13 | 10 | 農作業日誌には、気温、降水量 |
| 14 | 8 | 映画レビューの感情分析では |
| 15 | 6 | 駅前の定食屋では |
| 16 | 4 | 料理動画の |

## 数値一致

- ONNX padded vs PyTorch padded max abs diff: `7.62939e-05`
- PyTorch packed vs PyTorch padded max abs diff: `0`
- ONNX packed vs ONNX padded max abs diff: `1.52588e-05`

## 速度とメモリ

| path | mean ms | median ms | min ms | max ms | observed RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| padded ONNX | 458.51 | 454.67 | 409.01 | 558.29 | 1216.2 |
| packed ONNX | 75.44 | 72.01 | 70.00 | 97.16 | 1234.2 |

推定 4D attention mask は padded `8.00 MiB`、packed `3.11 MiB` である。
eager attention の score tensor 要素数の概算は packed / padded = `0.388` である。

## 実装メモ

packed 側は `input_ids: [1, total_tokens]` に連結し、`position_ids` を sequence ごとに 0 から振り直す。attention mask は `full_attention` と `sliding_attention` の dict として ModernBERT に渡し、4D additive mask によって sequence 間の attention を遮断する。
この PoC は ONNX Runtime の汎用 eager attention graph であり、FlashAttention2 の varlen kernel そのものを ONNX に移植したものではない。それでも pad token の embedding/MLP 計算と mask/score tensor の無駄を削る経路として、padding が極端に多い batch では改善が確認できる。

> macOS CPU での PoC 結果である。Linux GPU では provider を CUDAExecutionProvider に変え、同じ ONNX 入力形式で再測定する。
