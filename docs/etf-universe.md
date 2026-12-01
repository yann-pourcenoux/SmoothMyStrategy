# EUR ETF universe

The project trades a fixed universe of 100 ETFs, listed in `src/data/cfg/etfs_eur.json`.

## Selection rules

- Buyable on Avanza and traded in EUR. All 100 trade on Xetra, so the yfinance ticker is the Xetra symbol plus `.DE`.
- Long-only, unleveraged.
- Spread across regions, single countries, sectors, themes, factors, bonds and commodities, rather than ranked by popularity alone.
- Overlap kept low: when several ETFs track the same index, only the one with the most Avanza owners and longest history is kept. Broad funds (All-World, MSCI World, S&P 500) still overlap with the regional and sector picks.
- Price history on Yahoo Finance from 2019 or earlier, except `VVSM.DE` (semiconductors, Dec 2020).
- Not covered: defence and uranium ETFs (all listed in 2022 or later), physical gold and silver (sold as ETCs, not ETFs), Singapore (`XBAS.DE` has Yahoo data only from 2025).

Source: Avanza's ETF filter (`currencyCodes: eur`, `directions: long`), checked on 2026-12-01. Every ticker's latest Yahoo close matched Avanza's EUR price within 3%.

## List

| Group | Ticker | Name | ISIN | Data from |
| --- | --- | --- | --- | --- |
| Broad equity | `VWCE.DE` | Vanguard FTSE All-World UCITS ETF - (USD) Acc | IE00BK5BQT80 | 2019 |
| Broad equity | `EUNL.DE` | iShares Core MSCI World UCITS ETF USD (Acc) | IE00B4L5Y983 | 2009 |
| Broad equity | `IUSN.DE` | iShares MSCI World Small Cap UCITS ETF USD (Acc) | IE00BF4RFH31 | 2018 |
| Broad equity | `IS3N.DE` | iShares Core MSCI EM IMI UCITS ETF USD (Acc) | IE00BKM4GZ66 | 2014 |
| Broad equity | `SXR8.DE` | iShares Core S&P 500 UCITS ETF USD (Acc) | IE00B5BMR087 | 2010 |
| Broad equity | `SXRV.DE` | iShares NASDAQ 100 UCITS ETF USD (Acc) | IE00B53SZB19 | 2010 |
| Europe | `EUNK.DE` | iShares Core MSCI Europe UCITS ETF EUR (Acc) | IE00B4K48X80 | 2009 |
| Europe | `XESC.DE` | Xtrackers Euro Stoxx 50 UCITS ETF 1C | LU0380865021 | 2008 |
| Europe | `XXSC.DE` | Xtrackers MSCI Europe Small Cap UCITS ETF 1C | LU0322253906 | 2008 |
| Europe | `EXS1.DE` | iShares Core DAX UCITS ETF (DE) EUR (Acc) | DE0005933931 | 2008 |
| Europe | `DEAM.DE` | Invesco MDAX UCITS ETF Acc | IE00BHJYDV33 | 2019 |
| Europe | `IUSZ.DE` | iShares Core FTSE 100 UCITS ETF GBP (Dist) | IE0005042456 | 2016 |
| Europe | `VMID.DE` | Vanguard FTSE 250 UCITS ETF - (GBP) Dist | IE00BKX55Q28 | 2017 |
| Europe | `DX2G.DE` | Xtrackers CAC 40 UCITS ETF 1D | LU0322250985 | 2009 |
| Europe | `XESP.DE` | Xtrackers Spain UCITS ETF 1C | LU0592216393 | 2011 |
| Europe | `XB4A.DE` | Xtrackers ATX UCITS ETF 1C | LU0659579063 | 2011 |
| Europe | `LYMH.DE` | Amundi MSCI Greece UCITS ETF Dist | FR0010405431 | 2009 |
| Europe | `IBCJ.DE` | iShares MSCI Poland UCITS ETF USD (Acc) | IE00B4M7GH52 | 2011 |
| Europe | `LEER.DE` | Amundi MSCI Eastern Europe Ex Russia UCITS ETF Acc | LU1900066462 | 2019 |
| Europe | `XSMI.DE` | Xtrackers Switzerland UCITS ETF 1D | LU0274221281 | 2008 |
| Europe | `XDN0.DE` | Xtrackers MSCI Nordic UCITS ETF 1D | IE00B9MRHC27 | 2013 |
| Americas | `XRS2.DE` | Xtrackers Russell 2000 | IE00BJZ2DD79 | 2015 |
| Americas | `XDEW.DE` | Xtrackers S&P 500 Equal Weight UCITS ETF 1C | IE00BLNMYC90 | 2014 |
| Americas | `SXR2.DE` | iShares MSCI Canada UCITS ETF USD (Acc) | IE00B52SF786 | 2010 |
| Americas | `IQQB.DE` | iShares MSCI Brazil UCITS ETF USD (Dist) | IE00B0M63516 | 2008 |
| Americas | `D5BI.DE` | Xtrackers MSCI Mexico UCITS ETF 1C | LU0476289466 | 2010 |
| Asia-Pacific | `IQQJ.DE` | iShares MSCI Japan UCITS ETF USD (Dist) | IE00B02KXH56 | 2008 |
| Asia-Pacific | `IBC6.DE` | iShares MSCI Australia UCITS ETF USD (Acc) | IE00B5377D42 | 2010 |
| Asia-Pacific | `IQQC.DE` | iShares China Large Cap UCITS ETF USD (Dist) | IE00B02KXK85 | 2008 |
| Asia-Pacific | `DBX9.DE` | Xtrackers MSCI China A UCITS ETF 1C | LU0292109856 | 2008 |
| Asia-Pacific | `XCS5.DE` | Xtrackers MSCI India Swap UCITS ETF 1C | LU0514695187 | 2011 |
| Asia-Pacific | `IQQK.DE` | iShares MSCI Korea UCITS ETF USD (Dist) | IE00B0M63391 | 2008 |
| Asia-Pacific | `DBX5.DE` | Xtrackers MSCI Taiwan UCITS ETF 1C | LU0292109187 | 2008 |
| Asia-Pacific | `H4ZT.DE` | HSBC MSCI Indonesia UCITS ETF | IE00B46G8275 | 2011 |
| Asia-Pacific | `XCS4.DE` | Xtrackers MSCI Thailand UCITS ETF 1C | LU0514694701 | 2011 |
| Asia-Pacific | `XCS3.DE` | Xtrackers MSCI Malaysia UCITS ETF 1C | LU0514694370 | 2011 |
| Asia-Pacific | `XPQP.DE` | Xtrackers MSCI Philippines UCITS ETF 1C | LU0592215403 | 2011 |
| Middle East, Africa, frontier | `IUSS.DE` | iShares MSCI Saudi Arabia Capped UCITS ETF USD (Acc) | IE00BYYR0489 | 2019 |
| Middle East, Africa, frontier | `IQQ5.DE` | iShares MSCI Turkey UCITS ETF USD (Dist) | IE00B1FZS574 | 2008 |
| Middle East, Africa, frontier | `IBC4.DE` | iShares MSCI South Africa UCITS ETF USD (Acc) | IE00B52XQP83 | 2010 |
| Middle East, Africa, frontier | `DX2Z.DE` | Xtrackers S&P Select Frontier Swap UCITS ETF 1C | LU0328476410 | 2008 |
| World sectors | `XDWT.DE` | Xtrackers MSCI World Information Technology UCITS ETF 1C | IE00BM67HT60 | 2016 |
| World sectors | `XDWH.DE` | Xtrackers MSCI World Health Care UCITS ETF 1C | IE00BM67HK77 | 2016 |
| World sectors | `XDWF.DE` | Xtrackers MSCI World Financials UCITS ETF 1C | IE00BM67HL84 | 2017 |
| World sectors | `XDW0.DE` | Xtrackers MSCI World Energy UCITS ETF 1C | IE00BM67HM91 | 2016 |
| World sectors | `XDWI.DE` | Xtrackers MSCI World Industrials UCITS ETF 1C | IE00BM67HV82 | 2016 |
| World sectors | `XDWS.DE` | Xtrackers MSCI World Consumer Staples UCITS ETF 1C | IE00BM67HN09 | 2016 |
| World sectors | `XDWC.DE` | Xtrackers MSCI World Consumer Discretionary UCITS ETF 1C | IE00BM67HP23 | 2016 |
| World sectors | `XDWU.DE` | Xtrackers MSCI World Utilities UCITS ETF 1C | IE00BM67HQ30 | 2016 |
| World sectors | `XDWM.DE` | Xtrackers MSCI World Materials UCITS ETF 1C | IE00BM67HS53 | 2016 |
| World sectors | `XWTS.DE` | Xtrackers MSCI World Communication Services UCITS ETF 1C | IE00BM67HR47 | 2016 |
| Europe sectors | `EXV1.DE` | iShares STOXX Europe 600 Banks UCITS ETF (DE) | DE000A0F5UJ7 | 2008 |
| Europe sectors | `EXH5.DE` | iShares STOXX Europe 600 Insurance UCITS ETF (DE) | DE000A0H08K7 | 2008 |
| Europe sectors | `EXH1.DE` | iShares STOXX Europe 600 Oil & Gas UCITS ETF (DE) | DE000A0H08M3 | 2008 |
| Europe sectors | `EXV5.DE` | iShares STOXX Europe 600 Automobiles & Parts UCITS ETF (DE) EUR (Dist) | DE000A0Q4R28 | 2008 |
| Europe sectors | `EXV8.DE` | iShares STOXX Europe 600 Construction & Materials UCITS ETF (DE) | DE000A0H08F7 | 2008 |
| Europe sectors | `EXV7.DE` | iShares STOXX Europe 600 Chemicals UCITS ETF (DE) | DE000A0H08E0 | 2008 |
| Europe sectors | `EXV6.DE` | iShares STOXX Europe 600 Basic Resources UCITS ETF (DE) | DE000A0F5UK5 | 2008 |
| Europe sectors | `EXV2.DE` | iShares STOXX Europe 600 Telecommunications UCITS ETF (DE) | DE000A0H08R2 | 2008 |
| Europe sectors | `EXH3.DE` | iShares STOXX Europe 600 Food & Beverage UCITS ETF (DE) | DE000A0H08H3 | 2008 |
| Europe sectors | `EXV9.DE` | iShares STOXX Europe 600 Travel & Leisure UCITS ETF (DE) | DE000A0H08S0 | 2008 |
| US sectors | `IUS2.DE` | iShares S&P U.S. Banks UCITS ETF USD (Acc) | IE00BD3V0B10 | 2018 |
| US sectors | `2B70.DE` | iShares Nasdaq US Biotechnology UCITS ETF USD (Acc) | IE00BYXG2H39 | 2017 |
| US sectors | `SMLD.DE` | Invesco Morningstar US Energy Infrastructure MLP UCITS ETF Dist | IE00B8CJW150 | 2013 |
| US sectors | `VVSM.DE` | VanEck Semiconductor UCITS ETF - USD Acc | IE00BMC38736 | 2020 |
| Themes | `IQQH.DE` | iShares Global Clean Energy Transition UCITS ETF USD (Dist) | IE00B1XNHC34 | 2008 |
| Themes | `IQQQ.DE` | iShares Global Water UCITS ETF USD (Dist) | IE00B1TXK627 | 2008 |
| Themes | `IQQI.DE` | iShares Global Infrastructure UCITS ETF USD (Dist) | IE00B1FZS467 | 2008 |
| Themes | `TRET.DE` | VanEck Global Real Estate UCITS ETF | NL0009690239 | 2019 |
| Themes | `D5BK.DE` | Xtrackers FTSE Developed Europe Real Estate UCITS ETF 1C | LU0489337690 | 2010 |
| Themes | `L0CK.DE` | iShares Digital Security UCITS ETF USD (Acc) | IE00BG0J4C88 | 2018 |
| Themes | `2B76.DE` | iShares Automation & Robotics UCITS ETF USD (Acc) | IE00BYZK4552 | 2016 |
| Themes | `2B77.DE` | iShares Ageing Population UCITS ETF USD (Acc) | IE00BYZK4669 | 2016 |
| Themes | `IUSB.DE` | iShares Global Timber & Forestry UCITS ETF USD (Dist) | IE00B27YCF74 | 2010 |
| Themes | `WMIN.DE` | VanEck Global Mining UCITS ETF | IE00BDFBTQ78 | 2018 |
| Themes | `G2X.DE` | VanEck Gold Miners UCITS ETF | IE00BQQP9F84 | 2015 |
| Factors | `IS3Q.DE` | iShares Edge MSCI World Quality Factor UCITS ETF USD (Acc) | IE00BP3QZ601 | 2014 |
| Factors | `IS3S.DE` | iShares Edge MSCI World Value Factor UCITS ETF USD (Acc) | IE00BP3QZB59 | 2014 |
| Factors | `IS3R.DE` | iShares Edge MSCI World Momentum Factor UCITS ETF USD (Acc) | IE00BP3QZ825 | 2014 |
| Factors | `IQQ0.DE` | iShares Edge MSCI World Minimum Volatility UCITS ETF USD (Acc) | IE00B8FHGS14 | 2012 |
| Factors | `VGWD.DE` | Vanguard FTSE All-World High Dividend Yield UCITS ETF - (USD) Dist | IE00B8GKDB10 | 2017 |
| Factors | `SPYD.DE` | SPDR S&P U.S. Dividend Aristocrats UCITS ETF (Dist) | IE00B6YX5D40 | 2011 |
| Factors | `ZPRV.DE` | SPDR MSCI USA Small Cap Value Weighted UCITS ETF | IE00BSPLC413 | 2015 |
| Factors | `ZPRX.DE` | SPDR MSCI Europe Small Cap Value Weighted UCITS ETF | IE00BSPLC298 | 2015 |
| Bonds | `IS04.DE` | iShares $ Treasury Bond 20+yr UCITS ETF USD (Dist) | IE00BSKRJZ44 | 2015 |
| Bonds | `IUSU.DE` | iShares $ Treasury Bond 1-3yr UCITS ETF USD (Dist) | IE00B14X4S71 | 2008 |
| Bonds | `IUSM.DE` | iShares $ Treasury Bond 7-10yr UCITS ETF USD (Dist) | IE00B1FZS798 | 2009 |
| Bonds | `IBCL.DE` | iShares Govt Bond 15-30yr UCITS ETF EUR (Dist) | IE00B1FZS913 | 2009 |
| Bonds | `IS0L.DE` | iShares Germany Govt Bond UCITS ETF EUR (Dist) | IE00B5V94313 | 2012 |
| Bonds | `IS0M.DE` | iShares Italy Govt Bond UCITS ETF EUR (Dist) | IE00B7LW6Y90 | 2012 |
| Bonds | `IUST.DE` | iShares $ TIPS UCITS ETF USD (Acc) | IE00B1FZSC47 | 2008 |
| Bonds | `EUN5.DE` | iShares Core Corp Bond UCITS ETF EUR (Dist) | IE00B3F81R35 | 2009 |
| Bonds | `IS0R.DE` | iShares $ High Yield Corp Bond UCITS ETF USD (Dist) | IE00B4PY7Y77 | 2011 |
| Bonds | `EUNW.DE` | iShares High Yield Corp Bond UCITS ETF EUR (Dist) | IE00B66F4759 | 2010 |
| Bonds | `IUS7.DE` | iShares J.P. Morgan $ EM Bond UCITS ETF USD (Dist) | IE00B2NPKV68 | 2009 |
| Bonds | `XEON.DE` | Xtrackers II EUR Overnight Rate Swap UCITS ETF 1C | LU0290358497 | 2008 |
| Bonds | `EUNA.DE` | iShares Core Global Aggregate Bond UCITS ETF EUR Hedged (Acc) | IE00BDBRDM35 | 2017 |
| Bonds | `ZPRC.DE` | SPDR Refinitiv Global Convertible Bond UCITS ETF (Dist) | IE00BNH72088 | 2014 |
| Commodities | `EXXY.DE` | iShares Diversified Commodity Swap UCITS ETF (DE) | DE000A0H0728 | 2008 |
| Commodities | `WTIC.DE` | WisdomTree Enhanced Commodity UCITS ETF USD Acc | IE00BYMLZY74 | 2016 |
