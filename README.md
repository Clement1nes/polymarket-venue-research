# Polymarket as a trading venue: arbitrage, HFT and systematic strategies on recorded books

1 December 2026

## Summary

Polymarket's prices are right to within the cost of trading on them. We tested more than thirty rules on recorded order books between 16 Nov and 1 Dec 2026, and almost every one that looked good on a screen lost at the real offers.

- **The venue.** $128M traded in one day across 9,406 markets, two thirds of it sports. Spreads are a cent nearly everywhere, and a round trip still costs 1 to 10% because of depth.
- **Arbitrage.** Bundles and line pairs that must pay $1 showed $6,058 of paper profit in 104 games and lost about $2,100 when traded. Polymarket and Kalshi never disagreed by more than their fees before a game in 27,718 minutes.
- **High-frequency making.** On the 5-minute Bitcoin markets all resting orders together made +0.10% before rebates. A new quote loses unless its cancel is live about 0.13 s after the exchange tick, and a cancel sent from Europe arrives later than that.
- **Systematic taking.** Across 7.8 million fills takers lost 0.87%. They lost 74% on prices under 10c and made 3.7% at 90 to 97c, which did not survive as a passive rule.
- **Speed.** The book moves before public posts, score feeds and the other venue report the fact. Where the fact is an exchange price, the offers are gone within half a second.
- **Passive yield.** Makers keep the spread on trades under $2k and lose it on the 2% of trades that carry 73% of the dollars. Liquidity rewards pay 6 to 8% a year for carrying jump risk.

The practical reading: Polymarket is a venue where latency and queue position are already priced, and where the common screens for mispricing mislead. Four of them misled us, and the method section says how.

## The venue in one day

Sports is two thirds of Polymarket's turnover, and only two families trade fast enough to be called high-frequency. A screen on 26 Nov 2026 covered every market that traded in the previous 24 hours: 9,406 markets and $128.4M.

| Kind | Markets a day | Traded in 24 h | Taker fee per share | Pace on the busiest market |
| --- | --- | --- | --- | --- |
| Sports moneylines | 510 | $52.1M | 0.05 p(1-p) | 16 fills a minute in play; 74% of dollars in fills of $1k or more |
| Sports totals and spreads | 1,998 | $21.3M | 0.05 p(1-p) | under 1 fill a minute |
| Bitcoin up/down, 5 minutes | 242 | $11.2M | 0.05 p(1-p) | about 280 fills a minute; median fill $5 |
| Bitcoin up/down, 15 minutes | 96 | $2.3M | 0.05 p(1-p) | 24 fills a minute |
| Other coins up/down (ETH, SOL, XRP, DOGE) | about 1,500 | $2.2M | 0.01 p(1-p) | $3.7k a market on ETH 5-minute |
| Tech, economics, politics, crypto levels | about 1,500 | $22M | 0.01 to 0.05 p(1-p) | 0.1 to 0.2 fills a minute |

Quoted spreads are a cent or less nearly everywhere. Spread therefore does not separate the families; pace does.

The two fast families are different animals. Live sports trades in large clips, and the venue holds a marketable order for one second there. The 5-minute Bitcoin markets are a stream of $5 retail orders, about 1,300 book messages a second, with the price running from 52c to 99c inside one window.

Grouping the same day's markets by the site their rules settle on shows where the non-sports money sits: Chainlink price streams $16.0M, Binance candles $4.3M, markets that name no source $9.0M.

## Rules and costs that shape every strategy

Crossing the spread and back costs 1 to 10% of the stake in liquid markets, and far more at the extremes. No public signal we tested was worth more than about 3%.

### What a round trip costs

A random $500 round trip in the 250 most-traded politics markets on 1 Nov 2026, filled level by level on the recorded book with fees on both legs:

| Price of the token | Loss on the round trip |
| --- | --- |
| under 5c | 61% |
| 5 to 20c | 17.7% |
| 20 to 80c | 6.7% |
| 80 to 95c | 1.9% |
| above 95c | 0.25% |

Depth is the larger part of that cost. In one example a token bought at 70c with a 68c bid sold for 53.5c on average when $500 of it walked the bids.

### Venue rules, as documented on 26 Nov 2026

These come from [docs.polymarket.com](https://docs.polymarket.com/) and public endpoints. The venue changed fees, feed authentication and order queries within one month, so check each before relying on it.

| Topic | Rule | Consequence |
| --- | --- | --- |
| Taker fee | shares x rate x p x (1 - p); rate 0.05 on Bitcoin up/down and sports, 0.01 on many other families | Cheapest near 0 and 1, dearest at 50c |
| Maker rebate | A share of the taker fee your fills generate: 0% under $200k of 30-day weighted maker volume, then 3, 7, 10 and 15% | A new maker earns nothing extra |
| Hold on marketable orders | 1 s on sports; about 150 ms on 5-minute Bitcoin; none on most other families | A held order cannot be cancelled, and resting quotes get time to move |
| Order types | GTC, GTD, FOK, FAK; post-only; no amend | A requote is a cancel and a new order |
| Batches | Up to 15 orders a request, each judged separately | Multi-leg trades are not atomic |
| Sizes | Minimum 5 shares; 1c ticks, finer near the ends on some markets | Many persistent mispricings are smaller than the minimum |
| Rate limits | Per signer; 40 orders and 80 cancels a second at the lowest tier | Quote counts are capped by volume tier |
| Dead-man switch | An optional heartbeat; 10 s of silence queues a best-effort cancel-all | Not a guarantee |
| Market feed | One websocket, no sequence numbers, nothing replayed after a disconnect | A dropped message cannot be detected from the feed alone |
| Location | Matching in AWS London; many countries, including the US and UK, are close-only on the API | Latency is set by where you may legally host |
| Roadmap | A rewritten matching engine is promised as a drop-in replacement | Handling times measured today may not hold |

## Arbitrage

Mechanical arbitrage shows up on paper and loses money when traded. Gaps large enough to matter vanish within a second, and the ones that last hold a few dollars.

| Kind of arbitrage | Sample | On paper | Traded at the recorded book |
| --- | --- | --- | --- |
| One Yes of every outcome for under $1 (soccer home, draw, away) | 46 matches, 2.06M quoted seconds | 98 episodes, $27 | -$16 with no delay, -$27 at 1 s, -$47 at 3 to 6 s |
| Same, fee-free geopolitics events of 5 to 29 outcomes | 8 events, 613k quoted seconds | 10 episodes, $0.59 | Not worth trading: $5 to $15 at the top of the book |
| Same, politics and economics on a macro data day | 12 events, 1.04M quoted seconds | 28 episodes, $7.19 | +$7 with no delay, -$15 at 1 s, -$34 at 6 s |
| Two lines of one game that together must pay $1, before the game | 34,171 pairs in 8,692 games | 2 pairs under $1, by 1.1c and 0.2c | Nothing to trade |
| Same, in play, second by second | 104 games, 97.8M quoted pair-seconds | 428 moments, $6,058 | -$2,120 with a 1 s hold; -$2,151 with a 3 s hold and 3 s latency |
| Same team to win on Polymarket and lose on Kalshi, before the game | 53 games, 27,718 minutes | 0 minutes under $1 after fees | Cheapest bundle 2.9c over $1 |
| Same, in play | 7,817 minutes | 52 minutes, 14 lasting more than a minute | $3.63 in all |
| Strike ladders on a daily price index | 32 ladders | No pair cheaper than its payout after fees | Nothing to trade |

Three mechanics explain the gap between paper and traded results.

- **Legs are not atomic.** A full soccer bundle filled in 38% of episodes with no delay and 5% at 6 s. The stray leg is sold at the bid.
- **Most moments last one second.** In the in-play line test 41% of moments were a single second long and never filled both legs.
- **The lasting ones are one bad quoter in a dead market.** One college game held 156 moments longer than 5 s, worth $2,159 on paper and $10 to $140 traded. Its lines traded $0 to $260 in their whole lives. In the other 103 games, lasting moments added up to $0.72.

### Across venues

Polymarket and Kalshi agree to within a cent at the median on the same game. On decisive news Polymarket moves first: after a Polymarket jump of 10c or more, Kalshi's first 5c move came a median 23 s later across 29 jumps.

That lead is not a mechanical rule. Buying Kalshi's quoted ask after a Polymarket jump made +0.5c a contract on average, with 7 moments up and 16 down. Thin Polymarket markets spike and reverse while Kalshi rightly stays put.

The mirror trade lost outright. Buying on Polymarket after Kalshi jumps on an election night, across 134 races, lost 26% of $35,437, against a placebo at -6.7%.

## High-frequency market making: the 5-minute Bitcoin book

Resting orders as a whole earn the rebate and nothing else. A new quote loses unless its cancels are live about a tenth of a second after the exchange tick.

### One day of fills, from the resting side

Every fill of the 241 markets that closed in one 24-hour span, settled as the venue settled them: 353,503 fills, $5.71M paid by takers, $75.6k of fees.

| Resting side, share of the money it put up | Result | 95% interval |
| --- | --- | --- |
| Before the maker rebate | +0.10% | -0.76% to +0.99% |
| After a 20% rebate | +0.36% | -0.49% to +1.27% |
| Against wallets with 100 fills a day or fewer | +1.8% to +1.9% ($48k on $2.66M) | not computed |
| Against wallets with more than 100 fills a day | -1.2% to -1.5% (-$42k on $3.11M) | not computed |

Who is taking decides the result. Small wallets pay about $48k a day to whoever is resting, and fast wallets take about as much back from quotes that are stale. The busiest taker made 12,706 fills that day, paid $486k and was up $4,563 after fees.

### A quoting backtest on the recorded book

The rule was written down before any simulated fill was seen. It quotes 50 shares at the best bid and offer from the back of the queue, on a 50 ms clock, across 113 markets and 168,912 recorded trades. A trade through the price fills the quote in full, and the quote is still hit until its cancel lands.

The guarded version pulls a side when the last second of an exchange's Bitcoin trades implies the price moved half a cent against it.

![Profit per share of a plain and a guarded quote against the cancel delay](charts/quoting_by_delay.png)

*Own backtest on recorded order books · 113 five-minute Bitcoin markets of 25 Nov 2026 · delays 0.05 to 0.5 s*

| Quote | Fills | Traded | Profit at settlement | Markets up / down |
| --- | --- | --- | --- | --- |
| Every recorded trade, resting side (benchmark) | 165,348 | $2.90M | +$23,234 | 72 / 41 |
| Plain quote, 0.2 s | 21,583 | $396k | -$11,182 | 2 / 111 |
| Binance guard, 0.05 s | 15,841 | $223k | +$1,827 | 65 / 48 |
| Binance guard, 0.2 s | 11,651 | $205k | -$908 | 48 / 65 |
| Binance guard, 0.5 s | 8,499 | $167k | -$3,756 | 27 / 86 |

- The average resting order earns +0.40c a share. That goes to whoever is at the front of the queue and out of the way in time.
- A new quote at the back loses 0.8c to 1.8c a share at every delay. It is filled when the price is about to run through it and waits behind everyone else when it is not.
- Watching an exchange feed is worth about 1.2c a share. Each tenth of a second between 0.05 and 0.5 s costs about a third of a cent.
- About 0.19c of each figure is the rebate. A maker under $200k of monthly volume gets none, which moves the break-even nearer 0.1 s.

### Where the delay goes

Arrival of each Bitcoin trade minus the exchange's own time stamp, clocks corrected against NTP, measured on 26 Nov 2026 from two European machines:

| Feed | UK machine, median (fastest) | German data centre, median (fastest) |
| --- | --- | --- |
| Binance BTCUSDT | 118 ms (115) | 130 ms (127) |
| Coinbase BTC-USD | 68 ms (63) | 59 ms (55) |
| Kraken XBT/USD | 13 ms (5) | 29 ms (15) |
| Bitstamp BTC/USD | 19 ms (17) | 20 ms (18) |
| Polymarket API round trip | 37 ms (27) | 61 ms (52) |

A Binance floor of 115 to 128 ms that barely moves between two machines is distance, not a slow line. The tick alone uses nearly the whole allowance before the venue has handled the cancel.

A nearer exchange does not rescue it. Coinbase is a slightly better signal than Binance at every delay. Kraken arrives 100 ms sooner but trades a few times a second and mostly repeats Binance: its guard lost 0.37c a share at 0.1 s.

### The last seconds of a window

The certain side is never for sale. These markets settle on a 60-second average, so the outcome hardens by arithmetic as the window ends. A four-sigma rule called all 113 markets correctly by 5 s before the end, with no wrong call in 848.

Not one share of the sure side was on offer at 99c or less. The books held bids for it of $50k to $125k at 99c to 99.9c, waiting for a seller who does not come.

### The 15-minute sibling

The market text suggests settlement on a 15-minute average. The last 60 s against the 60 s before the start reproduces all 96 settlements of one day; the 15-minute average reproduces 82.

With the rule corrected, a fair-value model on one-second exchange prices tracked the market's mid to 4c. Trading its disagreements lost 6.8% on 288 fresh markets, and prices 30 s old did no worse than fresh ones. When the model and the book disagree, the book is right.

## Systematic taking: who wins when crossing the spread

Across 7.8 million taker fills, crossing the spread lost 0.87% after fees. The price paid matters far more than the topic.

The map covers every taker fill in every non-sports market that settled between 2 Oct and 16 Nov 2026, held to settlement, with a sale counted as a purchase of the other side. Takers paid $637.6M and lost $5.53M after $2.63M of fees.

![Taker return after fees by price paid](charts/taker_return_by_price.png)

*Own analysis of Polymarket's public fill data · 7,788,541 taker fills in 59,249 non-sports markets settled 2 Oct to 16 Nov 2026*

The 90 to 97c money sits in politics, geopolitics and the fee-free markets. Most of it is two elections settling the way the favourites pointed, so it may be informed buyers choosing their moment and not a bias anyone can buy.

Two follow-up tests say it is not a passive rule. Favourites bought three days before the end showed +3% on displayed prices and -4.2% at the real offers. Favourites bought on their last day made +12.9% on the half used to design the rule and -4.4% on the half held back.

By family, takers made money with an interval above zero in 23 of 151 families with at least 8 events and $50k traded. Among them are House seats on election night and daily temperature in six cities; all weather together is 0.0% on $38.7M.

### Rules that failed at the recorded book

| Rule | Sample | Result |
| --- | --- | --- |
| Copy the 100 best wallets 10 s after each purchase | 1,639 fills, 653 events | -0.7% (95% -5.2% to +3.6%) |
| Take the other side of the 100 worst wallets | 538 fills, 292 events, pre-registered | -16.0% |
| Follow sweeps of $10k or more, 6 s later, sell after 5 minutes | 422 trades in play, 95 in politics | -$36 and -$39 per $500, against -$43 and -$52 for small sweeps |
| Buy pre-game long shots in spreads and totals | 3,000 markets drawn without a volume filter | -29% (the filtered sample had shown +28% to +60%) |
| Buy No in mention markets, where the displayed price runs 8.9c above the outcome rate | 956 markets | -17.5%; the mirror trade -33.5% |
| Buy the bracket holding the day's running maximum temperature at 15:10 local | 85 city-days | -41% |
| Trade breaking news read from X by a language model, 6 s after the post | 22 trades on 11 events | -$48 per $500, against -$37 for random entries |

### What the wallets show

Who wins is persistent; how much is not. Wallets ranked on three weeks of October kept their order afterwards, with a rank correlation of 0.27 across 1,547 wallets. The top 100 then made +2.0%, an average experienced wallet +2.4%, and the bottom 100 lost 4.3%.

A copy does not inherit the skill. What the best wallets are good at is price and timing, and a purchase copied 10 s later pays about what that advantage is worth.

The winners' later money came from daily temperature markets, and most of it was made before the day began. They forecast; they do not read a table. Every price band in those markets won as often as it was priced, to within two cents.

Large trades do carry information. In politics the price moved about 0.4c further in the direction of a large sweep within an hour. That is worth about 3% of the stake, against a round trip costing 7 to 10%.

## Speed of information

No public secondary source we tested beats the book. Where the deciding fact is a machine-readable price, the book is empty within half a second.

| Where the fact appears | What the book had already done | Sample |
| --- | --- | --- |
| An exchange candle printing a level ("will Bitcoin reach $X") | Yes at 99c or less in 137 markets 1 s before the print, in 6 half a second after | 943 markets, late May to November |
| Headline accounts on X | The token rose 2.8c in the five minutes before the post and 0.8c in the five after | 67 signals |
| A public live score feed, for in-game events | Priced before the feed reported them | Games of 14 and 15 Nov 2026 |
| A leaderboard's own announcement account | Posted 18 to 24 minutes after the book moved | 15 moments |
| The other venue | Polymarket moved a median 23 s before Kalshi on decisive stories | 29 jumps |
| One-second exchange prices, 15-minute Bitcoin | Fresh prices did no better than prices 30 s old | 288 markets |

Making a news strategy faster did not help. A language model reading X lost $45.52 per $500 trade at 1 s, $48.42 at 6 s and $42.66 at 60 s. Of its 67 signals, 17 pointed at a token already asking 95c or more when the post appeared.

A "live" feed is also slower than it sounds. Our scanner scored a post within 6 s of posting 34% of the time, with a median of 7.7 s and a 90th percentile of 60 s.

### How long decisive news stays on offer

We took every move from 1 Aug to 11 Nov that ended at 90c or more, or 10c or less, and resolved that way. Of 214 with a usable book, 92 reached 95c within five minutes. The clock starts at the book's first 5c move, and the figure is the profit from taking every offer at 99c or less.

| Seconds after the first move | 0.5 | 3 | 10 | 30 | 60 |
| --- | --- | --- | --- | --- | --- |
| Moves with over $1k left | 16 | 14 | 11 | 7 | 7 |
| Total left, all 92 moves | $89k | $72k | $59k | $42k | $19k |
| Median per move | $11 | $9 | $7 | $2 | $2 |

The median move leaves a few dollars. About half of the 10 s total is one election call. A single corporate story later in November, outside this sample, left $41k at 10 s, two thirds as much as all 92 moves together. In that story the winning side stayed on offer at 33 to 50c for about 30 s after the first headline.

Such lags are real and rare: a handful in three and a half months. The profit also assumes the order reached the offers first, and the winner is known from hindsight.

## Passive strategies

Resting orders keep the spread on small trades and hand it to large informed ones. A newcomer at the back of the queue gets the bad fills and none of the good ones.

### What resting orders keep

Every trade in the 250 most-traded politics markets on 1 Nov 2026 (21,334 trades, $5.2M), measured from the resting order's side against the mid five minutes later, in cents a share:

| Trade size | Trades | Traded | Spread paid by takers | Kept by makers after 5 min | Tokens where makers were up |
| --- | --- | --- | --- | --- | --- |
| under $20 | 14,746 | $70k | 0.18 | +0.15 | 97% |
| $20 to $200 | 4,153 | $285k | 0.28 | +0.22 | 92% |
| $200 to $2k | 1,639 | $1.03M | 0.35 | +0.17 | 77% |
| $2k and over | 453 | $3.84M | 0.32 | -0.27 | 50% |
| All, dollar-weighted | 21,334 | $5.2M | 0.31 | -0.10 | 85% |

Trades of $2k and over are 2% of the count and 73% of the dollars. The same split appears in fee-free geopolitics markets. In live sports makers are down at five minutes on every trade size: in play, the takers are the informed side.

### A small maker at the back of the queue

| Test | Sample | Result |
| --- | --- | --- |
| $100 a side at the best bid and offer, politics | 5 days, 100 to 248 markets a day | Lost on all five days; 6 to 18% of market-days in profit |
| Same maker, quotes pulled for 10 minutes after a flagged news post | 150 market-days | No measurable difference: -$581 (95% -$3,881 to +$1,762) |
| Resting bids on pre-game favourites, held to settlement | 25 weekends | +3.65% on the first eight, +0.37% (-2.0% to +2.7%) on 17 fresh ones |
| Selling long-shot tickets from the back of the queue, mention markets | 71 large events, then 391 unseen ones | +1.2% on the first set, -1.3% on the second |

The orders that fill are the ones where the price is about to move through the quote. On pre-game favourites the filled orders won less often than the unfilled ones in both weekends first tested.

The ticket result is a warning about small samples. All resting sellers of long shots together kept 59c of every dollar takers paid for them. An order arriving last in the queue made money on 71 events and lost on the next 391.

### A news guard needs no news feed

We trained a classifier to flag posts likely to move a market 3c within ten minutes, on 37,230 post and market pairs split by time. A language model's reading of the post scored an AUC of 0.70 to 0.75. The price's own last ten minutes and last hour scored 0.86 to 0.89 without any feed. Adding the language model lifted that by 0.01 to 0.02.

The guard found the busy moments: flagged windows were 1.7% of the time and held 14% of the fills. The fills it avoided were no worse than the ones it kept.

### Liquidity rewards

Rewards are a modest yield for carrying jump risk. Of 100 politics markets, 14 carried a daily pool of $5 to $60, $460 a day in all.

| Where the quote rests | Fills in 56 market-days | Trading result | Rewards |
| --- | --- | --- | --- |
| At the best prices, $100 a side | not counted | -$696 | $31 to $37, plus $231 of fee rebate |
| A quarter of the way into the reward band | 11 | -$4.79 | $3.78 to $5.38 |
| Half way | 3 | +$0.36 | $1.69 to $2.40 |
| Three quarters | 1 | +$4.59 | $0.42 to $0.60 |

Half way into the band the yield is 3 to 4 cents a market a day on $200, or 6 to 8% a year on locked capital. Payouts under $1 are not made, so the size that earns anything is about thirty times that. Four days cannot measure the one risk the reward pays for: a jump through the quote on news.

## Method, and what misled us

Every result above is a fill at a recorded order book, level by level, with the taker fee paid. Rules were written down with a pass mark before they were run, and results were recorded whether they passed or not.

- **Data.** Level-2 books and trades recorded per token and day, Polymarket's public fill tape with wallets, Kalshi's public trades, and exchange trade feeds.
- **Both outcomes counted.** A signal that resolved the other way is a full loss, never dropped.
- **A harsh maker model.** A new order joins the back of the queue. The queue ahead shrinks only on trades at that price. A trade through the price fills the order in full.
- **Intervals resample the cluster.** Events, markets or days are resampled, not individual trades.

Four things produced false positives, each more than once.

| Trap | What it showed | What was true |
| --- | --- | --- |
| A lifetime-volume filter on the universe | Pre-game long shots in spreads and totals returned +28% to +60% | -29% on markets drawn without the filter. An alternate line passes the filter when the game goes its way |
| Displayed prices | Mention markets looked 8.9c too high | The display is the midpoint of a wide spread whose two edges are each well placed; both sides lost 17 to 33% |
| A screen that knows the winner | Offers at 90 to 99c during a run looked like $169k of profit in price-level markets | Those offers are the odds of an event that had not happened yet. The same screen on two other families lost 18 to 30% without hindsight |
| One sample | Copying the worst wallets lost 17%; a ticket seller made +1.2% | A second sample of the same size gave +1.4%; unseen events gave -1.3% |

## Limits, and what is left out

Nothing here is a live trading result, and nothing here is advice. Every figure is a replay of recorded books or public fills.

- Several tests cover one day or one afternoon: the 5-minute Bitcoin tape, the quoting backtest and the maker markouts.
- The quoting backtest counts a 20% rebate that a new maker no longer earns, and it does not model the hold on marketable orders.
- A recording cannot show how others would react to a new order, so queue priority bought by improving the price is untested.
- Kalshi publishes no historical book, so cross-venue sizes are unknown.
- The venue rules are as documented on 26 Nov 2026 and change often.
- The map of taker results covers six and a half weeks that include a US election.

**Left out on purpose.** A small number of rules passed their pre-registered backtests. They are not described here, and results that would identify them are omitted, including some families in the map of taker results. None of them has been traded live.

## Code

The code in this repository is what produced the figures above. It is research code: one file per experiment, each
with `run` and `report` steps that write one JSON line per unit of work under `data/` and skip what is already there.

| Section | Code |
|---|---|
| The venue in one day | `scripts/hft_screen.py` |
| What a round trip costs | `python -m polybt.run hurdle` (`polybt/sim.py`) |
| Arbitrage within an event and across lines | `polybt/arb.py`, `python -m polybt.run arb`, `python -m polybt.run ladder` |
| Polymarket against Kalshi | `polybt/xvenue.py`, `polybt/xlag.py`, `scripts/kalshi_lag.py`, `scripts/xlag_jumps.py`, `scripts/xlag_election.py` |
| One day of 5-minute Bitcoin fills | `scripts/btc5m_makers.py` |
| Quoting backtest and exchange guards | `scripts/btc5m_quotes.py` |
| Feed delays | `scripts/feed_delay.py` |
| Last seconds of a window | `scripts/btc5m_close.py`, `scripts/noon_close.py` |
| 15-minute Bitcoin | `polybt/crypto.py` |
| Map of taker results | `scripts/taker_map.py` |
| Favourites | `scripts/favourites.py`, `polybt/favbid.py`, `polybt/calib.py`, `polybt/confirm.py` |
| Wallets | `polybt/wallets.py`, `scripts/wallets_run.py` |
| Large trades | `polybt/flow.py` |
| Mention markets | `scripts/mention_fade.py`, `scripts/mention_flow.py`, `scripts/mention_tickets.py`, `scripts/kalshi_tickets.py`, `scripts/kalshi_mention_flow.py` |
| Temperature markets | `scripts/weather_peak.py`, `polybt/metar.py` |
| News read from X | `polybt/pipeline.py`, `polybt/signals.py`, `polybt/jev.py`, `polybt/sim.py` |
| Decisive news and price-touch markets | `scripts/news_lag.py`, `scripts/price_touch.py` |
| Maker markouts and the passive maker | `polybt/markout.py`, `polybt/maker.py` |
| News guard | `scripts/news_guard.py` |
| Liquidity rewards | `polybt/rewards.py` |

    pip install -r requirements.txt
    python -m pytest -q tests
    PYTHONPATH=. python scripts/<name>.py run
    PYTHONPATH=. python scripts/<name>.py report
    python -m polybt.run <command>

**Data is not included.** The recorded order books come from a commercial archive of recorded books (set `BOOK_ARCHIVE_URL`
and `BOOK_ARCHIVE_KEY`), fills from Polymarket's public data API, trades from Kalshi's public API, and Bitcoin trades from the
exchanges' public archives. Posts from X and the language-model scores need paid services (`POSTS_API_URL`, `POSTS_API_KEY`,
`TYPESAFE_API_KEY`). No key is in this repository.

**Not included:** the code for the rules left out of the report, the lab notebook the report was written from, and
the per-run report files. Some docstrings refer to that notebook ("README, ...") and to a `reports/` folder; those
references point at material that is not published here.
