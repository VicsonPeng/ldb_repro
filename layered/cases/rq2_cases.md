# RQ2 案例表（2026-12-14 固定，之後不再修改）

`rq2_cases.json` 的 SHA-256：`28a249e0d1f476e18b0ebd0a1df87a1c34117fc3db5c4bc7169a9799cb73404c`

MagicBrush test 的第 1、2 輪。L1、L2 用資料集的遮罩；「L1 改成」用同一個遮罩。編號對應檢查圖。

挑選方式：候選依固定亂數（seed 0）排序，由前往後看，不符合規則就排除，取到重疊 18 組、不重疊 17 組為止。挑選時沒有看過任何 LDB 的結果。

## 重疊（IoU ≥ 0.10）

| 編號 | IoU | 原本 | L1 | L1 改成 | L2 |
|---|---|---|---|---|---|
| 1 | 0.35 | a giraffe standing in the dirt | a monkey standing in the dirt | a zebra standing in the dirt | a car parked on the dirt |
| 2 | 0.12 | airport workers loading luggage | a large wooden crate | a large blue metal container | men in black suits standing on the tarmac |
| 6 | 0.12 | a rocky hillside behind a beach | ocean waves behind a sandy beach | green palm trees behind a sandy beach | a car parked on the sand |
| 7 | 0.30 | french fries in a styrofoam tray | carrots in a styrofoam tray | strawberries in a styrofoam tray | dollar bills in a styrofoam tray |
| 9 | 0.28 | surfboards standing in the sand | wooden legs of a lifeguard stand on the beach | a palm tree on the beach | a seagull standing on the beach |
| 10 | 0.23 | a white and blue train | a black bullet train | a red steam train | office buildings behind a train |
| 14 | 0.34 | a fence and grass behind a machine | a parking lot with cars behind a machine | a snowy field behind a machine | a person in a blue jacket leaning on a machine |
| 15 | 0.23 | broccoli, chicken and cheese on a plate | white rice on a plate | spaghetti with tomato sauce on a plate | a yellow plate |
| 19 | 0.20 | a white paper plate | a shiny blue ceramic plate | a round wooden board | a sandwich with vegetables |
| 21 | 0.12 | a patterned chair next to a bed | a wheelchair next to a bed | a wooden rocking chair next to a bed | a white hospital bed |
| 24 | 0.25 | a bed with polka dot sheets | a bed with a solid blue blanket | a bed with a bright red blanket | a television on a stand in a bedroom |
| 26 | 0.15 | an empty kitchen counter | a pizza on a kitchen counter | a bowl of fruit on a kitchen counter | a bottle of soda on a kitchen counter |
| 27 | 0.15 | a tennis racket leaning on a bench | a shovel leaning on a bench | an acoustic guitar leaning on a bench | a brown wooden pew |
| 28 | 0.18 | brown oak kitchen cabinets | yellow painted kitchen cabinets | dark blue painted kitchen cabinets | colorful butterflies in a kitchen |
| 29 | 0.23 | hot dogs covered with beans and cheese | scoops of vanilla ice cream on hot dogs | green lettuce and tomato slices on hot dogs | a red cherry on top of food |
| 32 | 0.28 | a stainless steel refrigerator | a white refrigerator | a red refrigerator | colorful stickers on a refrigerator door |
| 34 | 0.14 | a painting on a plain wall | a dining room with a table and chairs | a library with bookshelves | a cat sitting next to a dog |
| 35 | 0.14 | a dark wooden bar counter | a laboratory bench with glass flasks | a flower shop counter with bouquets | a green chalkboard on a wall with a clock |

## 不重疊（遮罩完全沒有接觸）

| 編號 | IoU | 原本 | L1 | L1 改成 | L2 |
|---|---|---|---|---|---|
| 41 | 0.00 | an open laptop computer | a white microwave oven | a vintage radio | a bowl of tomato soup |
| 42 | 0.00 | a dark ceiling above teddy bears | a brown grizzly bear | a large red balloon | a big gold star on a christmas tree |
| 43 | 0.00 | a laptop screen showing a web page | a laptop screen showing a green web page | a laptop screen showing a photo of a sunset | a ring binder on a desk |
| 44 | 0.00 | donuts in a black tray | canapes in a black tray | sushi rolls in a black tray | a cup of tea on a white table |
| 46 | 0.00 | a man with brown hair cooking | a man wearing a cowboy hat | a man wearing a white chef hat | a woman wearing a black witch hat |
| 48 | 0.00 | an empty space under a kitchen counter | an oven under a kitchen counter | wooden drawers under a kitchen counter | a watermelon on a kitchen counter |
| 49 | 0.00 | fried rice on a white plate | a slice of cake on a white plate | a green salad on a white plate | a glass of orange juice on a table |
| 50 | 0.00 | a baby bottle held by a hand | a large syringe held by a hand | an orange carrot held by a hand | a blue bucket |
| 52 | 0.00 | a hand holding a white game controller | a hand holding a gold trophy | a hand holding a red balloon | a man in a skeleton Halloween costume |
| 54 | 0.00 | an empty red bowl | a red bowl full of ice cream | a red bowl full of green apples | a glass blender full of vegetables |
| 55 | 0.00 | the bare back of a brown horse | a brown horse with a leather saddle | a brown horse covered with a blue blanket | horse hooves with metal horseshoes |
| 56 | 0.00 | a small child held by a woman | a large leather bag held by a woman | a brown teddy bear held by a woman | the head of a tiger |
| 60 | 0.00 | a clear plastic bowl | a red soda can | a blue coffee mug | a hot dog with yellow mustard |
| 61 | 0.00 | eyeglasses on a bed | dark sunglasses on a bed | a red book on a bed | a champagne bottle on a bed |
| 64 | 0.00 | a hot dog with onions | a ham and lettuce sandwich | a chocolate ice cream cone | a girl wearing a white helmet |
| 65 | 0.00 | a street behind a fruit stand | a person standing next to a fruit stand | a red bicycle next to a fruit stand | ripe yellow bananas |
| 69 | 0.00 | a snowy slope | a gorilla walking on a snowy slope | a wooden cabin on a snowy slope | lightning bolts in the sky over mountains |

## 排除的候選

| 理由 | 編號 |
|---|---|
| 移除東西或清空場景，這個方法沒有對應的 prompt | 3, 4, 8, 16, 30, 33, 36, 51, 58, 67, 68 |
| 改姿勢、動作、表情或開關狀態，不是看得到的物件或屬性 | 12, 20, 22, 47, 59, 66 |
| 第 2 輪要有第 1 輪的東西才成立，隱藏 L1 後 L2 沒有意義 | 11, 13, 17, 23, 38, 40 |
| 第 2 輪的遮罩幾乎蓋掉整個 L1，無從檢查 L1 有沒有保留 | 18, 25 |
| 遮罩和指令對不上 | 5, 31 |
| 遮罩小於畫面的 2% | 45, 53, 57, 63 |
| 兩輪加的是同一種東西，分不出 L1 有沒有消失 | 62 |

備用（符合規則，但名額已滿）：37、39、70。

第 19 組（陶瓷盤）和第 28 組（櫃子上漆）的指令沒有指定顏色，我們補上顏色，才看得出有沒有改成功。
