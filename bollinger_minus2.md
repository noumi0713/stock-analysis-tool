# 日足 −2σ 到達銘柄

状態: **partial** / 対象営業日: **2026-12-11**

一覧生成完了: 2026-12-12T10:17:26.002799+09:00 / 株価取得完了: 2026-12-12T10:16:18.980887+09:00

株価取得成功（品質適格） 3270 銘柄 / 取得失敗・品質除外 419 銘柄

全対象 3689 銘柄 / 判定済み 3268 銘柄 / 対象外・未取得 421 銘柄 / 到達 **174** 銘柄

条件: 調整後終値の20日単純平均 − 2×母標準偏差（ddof=0）に当日安値が到達。等値を含む。
引け後の確定バンドを使用。場中の即時通知ではありません。価格は最新終値と同じ円の尺度に換算。
新規到達＝前営業日は非該当。新規到達を先に、その中で当日の推計売買代金が大きい順。

[CSV](https://github.com/noumi0713/stock-analysis-tool/blob/swing-data-120d-latest/bollinger_minus2_latest.csv) / [JSON](https://github.com/noumi0713/stock-analysis-tool/blob/swing-data-120d-latest/bollinger_minus2_latest.json) / [取得状態・除外理由](https://github.com/noumi0713/stock-analysis-tool/blob/swing-data-120d-latest/bollinger_minus2_status.json)

## −2σから反発してMA20に接近・上抜け

直近5営業日以内に−2σへ到達し、終値が前日より上昇して当日の−2σを上回った銘柄。
「接近」は終値がMA20以下で乖離3％以内、かつ前日より乖離が縮小。
「上抜け」は前日終値がMA20以下で、当日終値がMA20を上回った銘柄。

| コード | 銘柄 | 判定 | 最終−2σ到達日 | 終値 | MA20 | 乖離 |
|---|---|---|---|---:|---:|---:|
| 2669 | カネ美食品 | 接近 | 2026-12-09 | 3,825.00 | 3,826.25 | -0.03% |
| 4429 | リックソフト | 接近 | 2026-12-11 | 630.00 | 630.55 | -0.09% |
| 2411 | ゲンダイエージェンシー | 接近 | 2026-12-11 | 438.00 | 438.40 | -0.09% |
| 9326 | 関通ホールディングス | 接近 | 2026-12-10 | 391.00 | 391.70 | -0.18% |
| 7813 | プラッツ | 接近 | 2026-12-11 | 795.00 | 796.55 | -0.19% |
| 4732 | ユー・エス・エス | 接近 | 2026-12-09 | 1,806.00 | 1,810.35 | -0.24% |
| 2305 | スタジオアリス | 接近 | 2026-12-08 | 1,810.00 | 1,817.45 | -0.41% |
| 3199 | 綿半ホールディングス | 接近 | 2026-12-09 | 1,217.00 | 1,225.05 | -0.66% |
| 5187 | クリエートメディック | 接近 | 2026-12-09 | 1,065.00 | 1,073.00 | -0.75% |
| 3662 | エイチームホールディングス | 接近 | 2026-12-08 | 817.00 | 823.70 | -0.81% |
| 3222 | ユナイテッド・スーパーマーケット・ホールディングス | 接近 | 2026-12-07 | 766.00 | 774.10 | -1.05% |
| 7686 | ひとまいる | 接近 | 2026-12-09 | 410.00 | 414.95 | -1.19% |
| 3577 | 東海染工 | 接近 | 2026-12-11 | 910.00 | 921.00 | -1.19% |
| 1840 | 土屋ホールディングス | 接近 | 2026-12-09 | 204.00 | 206.55 | -1.23% |
| 6546 | フルテック | 接近 | 2026-12-09 | 1,109.00 | 1,124.25 | -1.36% |
| 6182 | メタリアル | 接近 | 2026-12-11 | 392.00 | 397.60 | -1.41% |
| 9869 | 加藤産業 | 接近 | 2026-12-09 | 6,620.00 | 6,716.50 | -1.44% |
| 3802 | エコミック | 接近 | 2026-12-09 | 466.00 | 473.55 | -1.59% |
| 9986 | 蔵王産業 | 接近 | 2026-12-10 | 2,318.00 | 2,356.40 | -1.63% |
| 7222 | 日産車体 | 接近 | 2026-12-10 | 809.00 | 826.25 | -2.09% |
| 3922 | ＰＲ　ＴＩＭＥＳ | 接近 | 2026-12-09 | 2,145.00 | 2,191.65 | -2.13% |
| 2485 | ティア | 接近 | 2026-12-11 | 389.00 | 398.30 | -2.33% |
| 6090 | ヒューマン・メタボローム・テクノロジーズ | 接近 | 2026-12-07 | 535.00 | 548.35 | -2.43% |
| 3627 | テクミラホールディングス | 接近 | 2026-12-09 | 213.00 | 218.50 | -2.52% |
| 8066 | 三谷商事 | 接近 | 2026-12-11 | 2,678.00 | 2,748.70 | -2.57% |
| 6926 | 岡谷電機産業 | 接近 | 2026-12-08 | 171.00 | 175.65 | -2.65% |
| 8255 | アクシアル　リテイリング | 接近 | 2026-12-08 | 1,459.00 | 1,499.15 | -2.68% |
| 7879 | ノダ | 接近 | 2026-12-09 | 602.00 | 618.96 | -2.74% |
| 8013 | ナイガイ | 接近 | 2026-12-11 | 339.00 | 348.75 | -2.80% |
| 2393 | 日本ケアサプライ | 接近 | 2026-12-11 | 3,800.00 | 3,910.75 | -2.83% |
| 5952 | アマテイ | 上抜け | 2026-12-08 | 160.00 | 159.70 | +0.19% |
| 2169 | ＣＤＳ | 上抜け | 2026-12-09 | 1,717.00 | 1,711.70 | +0.31% |
| 1377 | サカタのタネ | 上抜け | 2026-12-09 | 4,185.00 | 4,159.33 | +0.62% |
| 4198 | テンダ | 上抜け | 2026-12-08 | 396.00 | 393.50 | +0.64% |
| 2183 | リニカル | 上抜け | 2026-12-08 | 196.00 | 192.45 | +1.84% |

## 当日−2σ到達銘柄

| コード | 銘柄 | 終値 | 安値 | −2σ | 終値も下限以下 | 新規到達 |
|---|---|---:|---:|---:|:---:|:---:|
| [8035](https://finance.yahoo.co.jp/quote/8035.T/chart) | 東京エレクトロン | 7,692.00 | 7,542.00 | 7,608.57 | — | ○ |
| [9983](https://finance.yahoo.co.jp/quote/9983.T/chart) | ファーストリテイリング | 75,270.00 | 75,270.00 | 76,195.33 | ○ | ○ |
| [6098](https://finance.yahoo.co.jp/quote/6098.T/chart) | リクルートホールディングス | 16,080.00 | 16,080.00 | 16,344.77 | ○ | ○ |
| [3563](https://finance.yahoo.co.jp/quote/3563.T/chart) | ＦＯＯＤ　＆　ＬＩＦＥ　ＣＯＭＰＡＮＩＥＳ | 5,055.00 | 5,040.00 | 5,253.03 | ○ | ○ |
| [7182](https://finance.yahoo.co.jp/quote/7182.T/chart) | ゆうちょ銀行 | 2,790.00 | 2,787.00 | 2,865.13 | ○ | ○ |
| [8308](https://finance.yahoo.co.jp/quote/8308.T/chart) | りそなホールディングス | 1,906.50 | 1,895.50 | 1,907.00 | ○ | ○ |
| [5108](https://finance.yahoo.co.jp/quote/5108.T/chart) | ブリヂストン | 4,305.00 | 4,235.00 | 4,265.09 | — | ○ |
| [1928](https://finance.yahoo.co.jp/quote/1928.T/chart) | 積水ハウス | 3,240.00 | 3,233.00 | 3,248.73 | ○ | ○ |
| [2702](https://finance.yahoo.co.jp/quote/2702.T/chart) | 日本マクドナルドホールディングス | 9,801.00 | 9,580.00 | 9,594.11 | — | ○ |
| [7269](https://finance.yahoo.co.jp/quote/7269.T/chart) | スズキ | 2,150.50 | 2,095.50 | 2,095.75 | — | ○ |
| [7550](https://finance.yahoo.co.jp/quote/7550.T/chart) | ゼンショーホールディングス | 12,370.00 | 12,010.00 | 12,581.94 | ○ | ○ |
| [6178](https://finance.yahoo.co.jp/quote/6178.T/chart) | 日本郵政 | 2,212.00 | 2,210.00 | 2,236.43 | ○ | ○ |
| [8601](https://finance.yahoo.co.jp/quote/8601.T/chart) | 大和証券グループ本社 | 1,630.00 | 1,629.00 | 1,638.07 | ○ | ○ |
| [5019](https://finance.yahoo.co.jp/quote/5019.T/chart) | 出光興産 | 1,108.00 | 1,108.00 | 1,118.99 | ○ | ○ |
| [5831](https://finance.yahoo.co.jp/quote/5831.T/chart) | しずおかフィナンシャルグループ | 2,810.50 | 2,802.00 | 2,830.52 | ○ | ○ |
| [3197](https://finance.yahoo.co.jp/quote/3197.T/chart) | すかいらーくホールディングス | 3,617.00 | 3,546.00 | 3,569.88 | — | ○ |
| [7272](https://finance.yahoo.co.jp/quote/7272.T/chart) | ヤマハ発動機 | 1,723.00 | 1,723.00 | 1,727.65 | ○ | ○ |
| [4088](https://finance.yahoo.co.jp/quote/4088.T/chart) | エア・ウォーター | 2,771.00 | 2,693.00 | 2,830.44 | ○ | ○ |
| [141A](https://finance.yahoo.co.jp/quote/141A.T/chart) | トライアルホールディングス | 3,650.00 | 3,600.00 | 3,637.89 | — | ○ |
| [6586](https://finance.yahoo.co.jp/quote/6586.T/chart) | マキタ | 5,175.00 | 5,173.00 | 5,245.69 | ○ | ○ |
| [3769](https://finance.yahoo.co.jp/quote/3769.T/chart) | ＧＭＯペイメントゲートウェイ | 7,211.00 | 7,107.00 | 7,423.26 | ○ | ○ |
| [7167](https://finance.yahoo.co.jp/quote/7167.T/chart) | めぶきフィナンシャルグループ | 1,301.00 | 1,301.00 | 1,313.50 | ○ | ○ |
| [8304](https://finance.yahoo.co.jp/quote/8304.T/chart) | あおぞら銀行 | 2,755.00 | 2,742.50 | 2,755.66 | ○ | ○ |
| [2587](https://finance.yahoo.co.jp/quote/2587.T/chart) | サントリービバレッジ＆フード | 5,233.00 | 5,152.00 | 5,167.85 | — | ○ |
| [7752](https://finance.yahoo.co.jp/quote/7752.T/chart) | リコー | 1,562.50 | 1,561.50 | 1,566.75 | ○ | ○ |
| [4536](https://finance.yahoo.co.jp/quote/4536.T/chart) | 参天製薬 | 1,957.50 | 1,948.00 | 1,951.48 | — | ○ |
| [8377](https://finance.yahoo.co.jp/quote/8377.T/chart) | ほくほくフィナンシャルグループ | 662.00 | 662.00 | 662.07 | ○ | ○ |
| [3397](https://finance.yahoo.co.jp/quote/3397.T/chart) | トリドールホールディングス | 4,992.00 | 4,967.00 | 5,039.80 | ○ | ○ |
| [7189](https://finance.yahoo.co.jp/quote/7189.T/chart) | 西日本フィナンシャルホールディングス | 3,968.00 | 3,968.00 | 3,982.78 | ○ | ○ |
| [7956](https://finance.yahoo.co.jp/quote/7956.T/chart) | ピジョン | 2,274.50 | 2,250.00 | 2,301.34 | ○ | ○ |
| [8022](https://finance.yahoo.co.jp/quote/8022.T/chart) | 美津濃 | 3,915.00 | 3,805.00 | 3,877.57 | — | ○ |
| [3994](https://finance.yahoo.co.jp/quote/3994.T/chart) | マネーフォワード | 5,874.00 | 5,801.00 | 5,823.11 | — | ○ |
| [7327](https://finance.yahoo.co.jp/quote/7327.T/chart) | 第四北越フィナンシャルグループ | 2,001.50 | 2,001.50 | 2,008.18 | ○ | ○ |
| [5830](https://finance.yahoo.co.jp/quote/5830.T/chart) | いよぎんホールディングス | 2,769.00 | 2,769.00 | 2,787.98 | ○ | ○ |
| [8334](https://finance.yahoo.co.jp/quote/8334.T/chart) | 群馬銀行 | 2,205.50 | 2,205.50 | 2,219.81 | ○ | ○ |
| [7564](https://finance.yahoo.co.jp/quote/7564.T/chart) | ワークマン | 5,040.00 | 4,985.00 | 5,001.24 | — | ○ |
| [8358](https://finance.yahoo.co.jp/quote/8358.T/chart) | スルガ銀行 | 2,323.00 | 2,323.00 | 2,354.22 | ○ | ○ |
| [3097](https://finance.yahoo.co.jp/quote/3097.T/chart) | 物語コーポレーション | 5,210.00 | 5,130.00 | 5,243.10 | ○ | ○ |
| [2695](https://finance.yahoo.co.jp/quote/2695.T/chart) | くら寿司 | 1,596.00 | 1,580.00 | 1,628.06 | ○ | ○ |
| [7337](https://finance.yahoo.co.jp/quote/7337.T/chart) | ひろぎんホールディングス | 1,951.00 | 1,951.00 | 1,972.15 | ○ | ○ |
| [8524](https://finance.yahoo.co.jp/quote/8524.T/chart) | 北洋銀行 | 1,023.00 | 1,023.00 | 1,025.41 | ○ | ○ |
| [4180](https://finance.yahoo.co.jp/quote/4180.T/chart) | Ａｐｐｉｅｒ　Ｇｒｏｕｐ | 1,233.00 | 1,233.00 | 1,235.08 | ○ | ○ |
| [4816](https://finance.yahoo.co.jp/quote/4816.T/chart) | 東映アニメーション | 3,335.00 | 3,300.00 | 3,302.68 | — | ○ |
| [6849](https://finance.yahoo.co.jp/quote/6849.T/chart) | 日本光電工業 | 1,435.00 | 1,430.00 | 1,441.74 | ○ | ○ |
| [3964](https://finance.yahoo.co.jp/quote/3964.T/chart) | オークネット | 1,157.00 | 1,155.00 | 1,165.46 | ○ | ○ |
| [4887](https://finance.yahoo.co.jp/quote/4887.T/chart) | サワイグループホールディングス | 1,459.00 | 1,459.00 | 1,463.60 | ○ | ○ |
| [2531](https://finance.yahoo.co.jp/quote/2531.T/chart) | 宝ホールディングス | 2,585.50 | 2,585.50 | 2,614.27 | ○ | ○ |
| [8522](https://finance.yahoo.co.jp/quote/8522.T/chart) | 名古屋銀行 | 5,240.00 | 5,240.00 | 5,284.31 | ○ | ○ |
| [4418](https://finance.yahoo.co.jp/quote/4418.T/chart) | ＪＤＳＣ | 1,007.00 | 1,001.00 | 1,002.86 | — | ○ |
| [5463](https://finance.yahoo.co.jp/quote/5463.T/chart) | 丸一鋼管 | 1,571.50 | 1,571.50 | 1,577.66 | ○ | ○ |
| [7846](https://finance.yahoo.co.jp/quote/7846.T/chart) | パイロットコーポレーション | 2,086.00 | 2,077.00 | 2,077.10 | — | ○ |
| [4927](https://finance.yahoo.co.jp/quote/4927.T/chart) | ポーラ・オルビスホールディングス | 1,442.00 | 1,428.50 | 1,433.52 | — | ○ |
| [9166](https://finance.yahoo.co.jp/quote/9166.T/chart) | ＧＥＮＤＡ | 548.00 | 542.00 | 554.07 | ○ | ○ |
| [7279](https://finance.yahoo.co.jp/quote/7279.T/chart) | ハイレックスコーポレーション | 1,909.00 | 1,860.00 | 1,886.52 | — | ○ |
| [8219](https://finance.yahoo.co.jp/quote/8219.T/chart) | 青山商事 | 753.00 | 753.00 | 761.32 | ○ | ○ |
| [7199](https://finance.yahoo.co.jp/quote/7199.T/chart) | プレミアグループ | 1,760.00 | 1,760.00 | 1,771.05 | ○ | ○ |
| [9409](https://finance.yahoo.co.jp/quote/9409.T/chart) | テレビ朝日ホールディングス | 3,430.00 | 3,410.00 | 3,426.71 | — | ○ |
| [9936](https://finance.yahoo.co.jp/quote/9936.T/chart) | 王将フードサービス | 2,913.00 | 2,902.00 | 2,904.23 | — | ○ |
| [9556](https://finance.yahoo.co.jp/quote/9556.T/chart) | ＩＮＴＬＯＯＰ | 1,529.00 | 1,430.00 | 1,546.45 | ○ | ○ |
| [7740](https://finance.yahoo.co.jp/quote/7740.T/chart) | タムロン | 1,312.00 | 1,311.00 | 1,314.68 | ○ | ○ |
| [4553](https://finance.yahoo.co.jp/quote/4553.T/chart) | 東和薬品 | 3,045.00 | 3,045.00 | 3,059.59 | ○ | ○ |
| [7381](https://finance.yahoo.co.jp/quote/7381.T/chart) | ＣＣＩグループ | 888.00 | 888.00 | 892.58 | ○ | ○ |
| [3193](https://finance.yahoo.co.jp/quote/3193.T/chart) | エターナルホスピタリティグループ | 1,240.00 | 1,240.00 | 1,255.86 | ○ | ○ |
| [3880](https://finance.yahoo.co.jp/quote/3880.T/chart) | 大王製紙 | 995.00 | 990.00 | 1,002.02 | ○ | ○ |
| [4051](https://finance.yahoo.co.jp/quote/4051.T/chart) | ＧＭＯフィナンシャルゲート | 5,370.00 | 5,340.00 | 5,529.16 | ○ | ○ |
| [6960](https://finance.yahoo.co.jp/quote/6960.T/chart) | フクダ電子 | 9,750.00 | 9,660.00 | 9,671.00 | — | ○ |
| [7611](https://finance.yahoo.co.jp/quote/7611.T/chart) | ハイデイ日高 | 3,365.00 | 3,315.00 | 3,320.53 | — | ○ |
| [7350](https://finance.yahoo.co.jp/quote/7350.T/chart) | おきなわフィナンシャルグループ | 6,070.00 | 6,070.00 | 6,121.79 | ○ | ○ |
| [3903](https://finance.yahoo.co.jp/quote/3903.T/chart) | ｇｕｍｉ | 116.00 | 102.00 | 112.55 | — | ○ |
| [5842](https://finance.yahoo.co.jp/quote/5842.T/chart) | インテグラル・グループ | 2,192.00 | 2,192.00 | 2,215.18 | ○ | ○ |
| [9310](https://finance.yahoo.co.jp/quote/9310.T/chart) | 日本トランスシティ | 1,221.00 | 1,209.00 | 1,211.81 | — | ○ |
| [4027](https://finance.yahoo.co.jp/quote/4027.T/chart) | テイカ | 2,350.00 | 2,343.00 | 2,355.88 | ○ | ○ |
| [2983](https://finance.yahoo.co.jp/quote/2983.T/chart) | アールプランナー | 1,156.00 | 1,154.00 | 1,224.51 | ○ | ○ |
| [1766](https://finance.yahoo.co.jp/quote/1766.T/chart) | 東建コーポレーション | 13,200.00 | 13,150.00 | 13,266.74 | ○ | ○ |
| [4664](https://finance.yahoo.co.jp/quote/4664.T/chart) | アール・エス・シー | 851.00 | 834.00 | 853.25 | ○ | ○ |
| [8927](https://finance.yahoo.co.jp/quote/8927.T/chart) | 明豊エンタープライズ | 392.00 | 391.00 | 410.14 | ○ | ○ |
| [8715](https://finance.yahoo.co.jp/quote/8715.T/chart) | アニコム　ホールディングス | 975.00 | 974.00 | 979.66 | ○ | ○ |
| [6226](https://finance.yahoo.co.jp/quote/6226.T/chart) | 守谷輸送機工業 | 1,782.00 | 1,782.00 | 1,808.21 | ○ | ○ |
| [6184](https://finance.yahoo.co.jp/quote/6184.T/chart) | 鎌倉新書 | 537.00 | 537.00 | 555.38 | ○ | ○ |
| [9536](https://finance.yahoo.co.jp/quote/9536.T/chart) | 西部ガスホールディングス | 2,747.00 | 2,747.00 | 2,756.62 | ○ | ○ |
| [2674](https://finance.yahoo.co.jp/quote/2674.T/chart) | ハードオフコーポレーション | 2,332.00 | 2,314.00 | 2,330.32 | — | ○ |
| [7085](https://finance.yahoo.co.jp/quote/7085.T/chart) | カーブスホールディングス | 1,045.00 | 1,044.00 | 1,046.32 | ○ | ○ |
| [9658](https://finance.yahoo.co.jp/quote/9658.T/chart) | ビジネスブレイン太田昭和 | 1,527.00 | 1,520.00 | 1,521.79 | — | ○ |
| [8131](https://finance.yahoo.co.jp/quote/8131.T/chart) | ミツウロコグループホールディングス | 2,520.00 | 2,501.00 | 2,515.94 | — | ○ |
| [6255](https://finance.yahoo.co.jp/quote/6255.T/chart) | エヌ・ピー・シー | 563.00 | 560.00 | 561.79 | — | ○ |
| [8713](https://finance.yahoo.co.jp/quote/8713.T/chart) | フィデアホールディングス | 2,223.00 | 2,220.00 | 2,229.36 | ○ | ○ |
| [4441](https://finance.yahoo.co.jp/quote/4441.T/chart) | トビラシステムズ | 1,350.00 | 1,345.00 | 1,348.02 | — | ○ |
| [5757](https://finance.yahoo.co.jp/quote/5757.T/chart) | ＣＫサンエツ | 4,180.00 | 4,125.00 | 4,164.84 | — | ○ |
| [4420](https://finance.yahoo.co.jp/quote/4420.T/chart) | イーソル | 809.00 | 808.00 | 808.82 | — | ○ |
| [7366](https://finance.yahoo.co.jp/quote/7366.T/chart) | ＬＩＴＡＬＩＣＯ | 1,912.00 | 1,912.00 | 1,920.63 | ○ | ○ |
| [8066](https://finance.yahoo.co.jp/quote/8066.T/chart) | 三谷商事 | 2,678.00 | 2,601.00 | 2,609.60 | — | ○ |
| [3694](https://finance.yahoo.co.jp/quote/3694.T/chart) | オプティム | 355.00 | 355.00 | 357.91 | ○ | ○ |
| [2294](https://finance.yahoo.co.jp/quote/2294.T/chart) | 柿安本店 | 2,505.00 | 2,482.00 | 2,488.04 | — | ○ |
| [4168](https://finance.yahoo.co.jp/quote/4168.T/chart) | ヤプリ | 691.00 | 686.00 | 705.59 | ○ | ○ |
| [150A](https://finance.yahoo.co.jp/quote/150A.T/chart) | ＪＳＨ | 683.00 | 679.00 | 699.06 | ○ | ○ |
| [3542](https://finance.yahoo.co.jp/quote/3542.T/chart) | ベガコーポレーション | 1,370.00 | 1,349.00 | 1,351.23 | — | ○ |
| [4687](https://finance.yahoo.co.jp/quote/4687.T/chart) | ＴＤＣソフト | 1,063.00 | 1,058.00 | 1,059.23 | — | ○ |
| [3843](https://finance.yahoo.co.jp/quote/3843.T/chart) | フリービット | 1,949.00 | 1,936.00 | 1,969.51 | ○ | ○ |
| [3180](https://finance.yahoo.co.jp/quote/3180.T/chart) | ビューティガレージ | 1,360.00 | 1,334.00 | 1,359.81 | — | ○ |
| [8185](https://finance.yahoo.co.jp/quote/8185.T/chart) | チヨダ | 930.00 | 929.00 | 931.08 | ○ | ○ |
| [4840](https://finance.yahoo.co.jp/quote/4840.T/chart) | トライアイズ | 753.00 | 747.00 | 789.56 | ○ | ○ |
| [7608](https://finance.yahoo.co.jp/quote/7608.T/chart) | エスケイジャパン | 686.00 | 666.00 | 674.16 | — | ○ |
| [194A](https://finance.yahoo.co.jp/quote/194A.T/chart) | ＷＯＬＶＥＳ　ＨＡＮＤ | 1,130.00 | 1,127.00 | 1,129.98 | — | ○ |
| [2935](https://finance.yahoo.co.jp/quote/2935.T/chart) | ピックルスホールディングス | 1,132.00 | 1,110.00 | 1,122.13 | — | ○ |
| [2676](https://finance.yahoo.co.jp/quote/2676.T/chart) | 高千穂交易 | 1,952.00 | 1,945.00 | 1,946.24 | — | ○ |
| [6445](https://finance.yahoo.co.jp/quote/6445.T/chart) | ジャノメ | 1,466.00 | 1,463.00 | 1,471.66 | ○ | ○ |
| [8006](https://finance.yahoo.co.jp/quote/8006.T/chart) | ユアサ・フナショク | 1,354.00 | 1,311.00 | 1,311.84 | — | ○ |
| [3306](https://finance.yahoo.co.jp/quote/3306.T/chart) | ＳＥＩＭＡホールディングス | 338.00 | 338.00 | 342.10 | ○ | ○ |
| [2991](https://finance.yahoo.co.jp/quote/2991.T/chart) | ランドネット | 372.00 | 372.00 | 415.79 | ○ | ○ |
| [6094](https://finance.yahoo.co.jp/quote/6094.T/chart) | フリークアウト・ホールディングス | 412.00 | 411.00 | 413.51 | ○ | ○ |
| [8931](https://finance.yahoo.co.jp/quote/8931.T/chart) | 和田興産 | 1,125.00 | 1,119.00 | 1,122.07 | — | ○ |
| [4192](https://finance.yahoo.co.jp/quote/4192.T/chart) | スパイダープラス | 268.00 | 262.00 | 262.88 | — | ○ |
| [4241](https://finance.yahoo.co.jp/quote/4241.T/chart) | アテクト | 532.00 | 512.00 | 525.00 | — | ○ |
| [7352](https://finance.yahoo.co.jp/quote/7352.T/chart) | ＴＷＯＳＴＯＮＥ＆Ｓｏｎｓ | 280.00 | 280.00 | 282.85 | ○ | ○ |
| [3936](https://finance.yahoo.co.jp/quote/3936.T/chart) | グローバルウェイ | 108.00 | 106.00 | 106.25 | — | ○ |
| [2393](https://finance.yahoo.co.jp/quote/2393.T/chart) | 日本ケアサプライ | 3,800.00 | 3,730.00 | 3,749.06 | — | ○ |
| [2776](https://finance.yahoo.co.jp/quote/2776.T/chart) | 新都ホールディングス | 68.00 | 67.00 | 67.65 | — | ○ |
| [6496](https://finance.yahoo.co.jp/quote/6496.T/chart) | 中北製作所 | 4,400.00 | 4,280.00 | 4,292.31 | — | ○ |
| [5612](https://finance.yahoo.co.jp/quote/5612.T/chart) | 日本鋳鉄管 | 1,285.00 | 1,285.00 | 1,288.69 | ○ | ○ |
| [6182](https://finance.yahoo.co.jp/quote/6182.T/chart) | メタリアル | 392.00 | 375.00 | 381.27 | — | ○ |
| [7063](https://finance.yahoo.co.jp/quote/7063.T/chart) | Ｂｉｒｄｍａｎ | 33.00 | 31.00 | 32.56 | — | ○ |
| [297A](https://finance.yahoo.co.jp/quote/297A.T/chart) | アルピコホールディングス | 190.00 | 190.00 | 190.80 | ○ | ○ |
| [4347](https://finance.yahoo.co.jp/quote/4347.T/chart) | ブロードメディア | 2,472.00 | 2,471.00 | 2,483.32 | ○ | ○ |
| [4880](https://finance.yahoo.co.jp/quote/4880.T/chart) | セルソース | 255.00 | 250.00 | 250.68 | — | ○ |
| [7604](https://finance.yahoo.co.jp/quote/7604.T/chart) | 梅の花グループ | 881.00 | 879.00 | 883.44 | ○ | ○ |
| [3998](https://finance.yahoo.co.jp/quote/3998.T/chart) | すららネット | 191.00 | 172.00 | 175.05 | — | ○ |
| [5982](https://finance.yahoo.co.jp/quote/5982.T/chart) | マルゼン | 3,735.00 | 3,725.00 | 3,731.44 | — | ○ |
| [5026](https://finance.yahoo.co.jp/quote/5026.T/chart) | トリプルアイズ | 328.00 | 322.00 | 329.58 | ○ | ○ |
| [475A](https://finance.yahoo.co.jp/quote/475A.T/chart) | ギミック | 446.00 | 420.00 | 420.54 | — | ○ |
| [7621](https://finance.yahoo.co.jp/quote/7621.T/chart) | うかい | 3,050.00 | 3,035.00 | 3,036.11 | — | ○ |
| [8107](https://finance.yahoo.co.jp/quote/8107.T/chart) | キムラタン | 22.00 | 21.00 | 21.37 | — | ○ |
| [7578](https://finance.yahoo.co.jp/quote/7578.T/chart) | ニチリョク | 43.00 | 41.00 | 41.20 | — | ○ |
| [6549](https://finance.yahoo.co.jp/quote/6549.T/chart) | ディーエムソリューションズ | 830.00 | 830.00 | 830.75 | ○ | ○ |
| [7836](https://finance.yahoo.co.jp/quote/7836.T/chart) | アビックス | 68.00 | 67.00 | 67.38 | — | ○ |
| [3494](https://finance.yahoo.co.jp/quote/3494.T/chart) | マリオン | 350.00 | 335.00 | 335.74 | — | ○ |
| [4925](https://finance.yahoo.co.jp/quote/4925.T/chart) | ハーバー研究所 | 1,627.00 | 1,627.00 | 1,627.88 | ○ | ○ |
| [4735](https://finance.yahoo.co.jp/quote/4735.T/chart) | 京進 | 240.00 | 231.00 | 233.54 | — | ○ |
| [6579](https://finance.yahoo.co.jp/quote/6579.T/chart) | ログリー | 306.00 | 300.00 | 300.23 | — | ○ |
| [2411](https://finance.yahoo.co.jp/quote/2411.T/chart) | ゲンダイエージェンシー | 438.00 | 435.00 | 436.00 | — | ○ |
| [9816](https://finance.yahoo.co.jp/quote/9816.T/chart) | ストライダーズ | 213.00 | 212.00 | 212.00 | — | ○ |
| [6758](https://finance.yahoo.co.jp/quote/6758.T/chart) | ソニーグループ | 4,091.00 | 4,066.00 | 4,090.54 | — | — |
| [4751](https://finance.yahoo.co.jp/quote/4751.T/chart) | サイバーエージェント | 1,275.50 | 1,259.00 | 1,271.25 | — | — |
| [7581](https://finance.yahoo.co.jp/quote/7581.T/chart) | サイゼリヤ | 8,090.00 | 7,920.00 | 8,214.26 | ○ | — |
| [3064](https://finance.yahoo.co.jp/quote/3064.T/chart) | ＭｏｎｏｔａＲＯ | 2,345.50 | 2,313.00 | 2,356.06 | ○ | — |
| [4819](https://finance.yahoo.co.jp/quote/4819.T/chart) | デジタルガレージ | 1,693.00 | 1,685.00 | 1,883.27 | ○ | — |
| [4587](https://finance.yahoo.co.jp/quote/4587.T/chart) | ペプチドリーム | 825.00 | 823.00 | 857.66 | ○ | — |
| [4784](https://finance.yahoo.co.jp/quote/4784.T/chart) | ＧＭＯインターネット | 313.00 | 313.00 | 317.58 | ○ | — |
| [5132](https://finance.yahoo.co.jp/quote/5132.T/chart) | ｐｌｕｓｚｅｒｏ | 1,011.00 | 986.00 | 1,209.66 | ○ | — |
| [3653](https://finance.yahoo.co.jp/quote/3653.T/chart) | モルフォ | 583.00 | 583.00 | 603.10 | ○ | — |
| [2929](https://finance.yahoo.co.jp/quote/2929.T/chart) | ファーマフーズ | 479.00 | 469.00 | 486.63 | ○ | — |
| [5930](https://finance.yahoo.co.jp/quote/5930.T/chart) | 文化シヤッター | 1,836.00 | 1,836.00 | 1,848.33 | ○ | — |
| [8739](https://finance.yahoo.co.jp/quote/8739.T/chart) | スパークス・グループ | 2,284.00 | 2,284.00 | 2,317.97 | ○ | — |
| [6619](https://finance.yahoo.co.jp/quote/6619.T/chart) | ダブル・スコープ | 73.00 | 73.00 | 76.94 | ○ | — |
| [3810](https://finance.yahoo.co.jp/quote/3810.T/chart) | サイバーステップホールディングス | 129.00 | 113.00 | 121.46 | — | — |
| [2437](https://finance.yahoo.co.jp/quote/2437.T/chart) | Ｓｈｉｎｗａ　Ｗｉｓｅ　Ｈｏｌｄｉｎｇｓ | 512.00 | 494.00 | 517.80 | ○ | — |
| [8029](https://finance.yahoo.co.jp/quote/8029.T/chart) | ルックホールディングス | 2,651.00 | 2,651.00 | 2,654.01 | ○ | — |
| [6969](https://finance.yahoo.co.jp/quote/6969.T/chart) | 松尾電機 | 949.00 | 919.00 | 930.68 | — | — |
| [4263](https://finance.yahoo.co.jp/quote/4263.T/chart) | サスメド | 174.00 | 174.00 | 179.57 | ○ | — |
| [559A](https://finance.yahoo.co.jp/quote/559A.T/chart) | 梅乃宿酒造 | 934.00 | 925.00 | 940.10 | ○ | — |
| [4584](https://finance.yahoo.co.jp/quote/4584.T/chart) | キッズウェル・バイオ | 126.00 | 126.00 | 126.34 | ○ | — |
| [4576](https://finance.yahoo.co.jp/quote/4576.T/chart) | デ・ウエスタン・セラピテクス研究所 | 43.00 | 42.00 | 42.38 | — | — |
| [2485](https://finance.yahoo.co.jp/quote/2485.T/chart) | ティア | 389.00 | 386.00 | 387.75 | — | — |
| [3845](https://finance.yahoo.co.jp/quote/3845.T/chart) | アイフリークモバイル | 270.00 | 267.00 | 271.24 | ○ | — |
| [6086](https://finance.yahoo.co.jp/quote/6086.T/chart) | シンメンテホールディングス | 965.00 | 959.00 | 959.37 | — | — |
| [4892](https://finance.yahoo.co.jp/quote/4892.T/chart) | サイフューズ | 454.00 | 452.00 | 458.69 | ○ | — |
| [4811](https://finance.yahoo.co.jp/quote/4811.T/chart) | ドリーム・アーツ | 791.00 | 777.00 | 814.77 | ○ | — |
| [4317](https://finance.yahoo.co.jp/quote/4317.T/chart) | レイ | 482.00 | 474.00 | 493.54 | ○ | — |
| [8013](https://finance.yahoo.co.jp/quote/8013.T/chart) | ナイガイ | 339.00 | 334.00 | 336.12 | — | — |
| [3577](https://finance.yahoo.co.jp/quote/3577.T/chart) | 東海染工 | 910.00 | 888.00 | 905.05 | — | — |
| [4429](https://finance.yahoo.co.jp/quote/4429.T/chart) | リックソフト | 630.00 | 600.00 | 608.53 | — | — |
| [9656](https://finance.yahoo.co.jp/quote/9656.T/chart) | グリーンランドリゾート | 595.00 | 588.00 | 592.63 | — | — |
| [3512](https://finance.yahoo.co.jp/quote/3512.T/chart) | 日本フエルト | 945.00 | 931.00 | 948.16 | ○ | — |
| [2806](https://finance.yahoo.co.jp/quote/2806.T/chart) | ユタカフーズ | 1,806.00 | 1,800.00 | 1,802.58 | — | — |
| [7813](https://finance.yahoo.co.jp/quote/7813.T/chart) | プラッツ | 795.00 | 780.00 | 781.44 | — | — |

条件到達の監視一覧。買い推奨や反発確率ではありません。
