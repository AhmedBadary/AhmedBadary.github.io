---
layout: NotesPage
title: Stock Prediction with LSTMs <br /> Experiments
permalink: /work_files/research/stock_prediction
prevLink: /work_files/research/ts
---

Working notes from an experiment on predicting daily stock prices (mostly AAPL) with neural networks. The numbers are observations from single runs, not benchmarks.  

* [TimeSeries Forecasting (note)](/work_files/research/ts)  

## The Problem
{: #content1}

1. **Why Stock Movement Prediction is Hard:**{: style="color: SteelBlue"}{: .bodyContents1 #bodyContents11}  
    * __High market stochasticity__: the market is highly stochastic (random).  
    * __Temporally-dependent prediction__: we make temporally-dependent predictions.  
    * __Chaotic market information__: from chaotic data.  
2. **Input Shape:**{: style="color: SteelBlue"}{: .bodyContents1 #bodyContents12}  
    The network expects `(#inputs, #time-steps, #features/step)`, i.e. `(#inputs, #days, #features/day)`.  
3. **Baseline:**{: style="color: SteelBlue"}{: .bodyContents1 #bodyContents13}  
    Predict that tomorrow equals today. The previous-day MSE is `4.72e-05`:  

    ~~~ python
    y = y_test.reshape((344, 1))
    np.mean((y[1:] - np.roll(y, 1)[1:])**2)
    ~~~
4. **Risk vs Volatility:**{: style="color: SteelBlue"}{: .bodyContents1 #bodyContents14}  
    * Risk = Variance, Volatility = Standard Deviation.  
    * Known factors: momentum, value, dividend, size, beta, seasonality, short term reversal, etc.  
        > Authors to start with: Jegadeesh, Basu, Fama, French, Carhart, Shiller.  

***

## The Model
{: #content2}

1. **Conv + LSTM in Keras:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents21}  

    ~~~ python
    def build_model(layers):
        inputs = keras.layers.Input(shape=(None, 6))
        x = keras.layers.Conv1D(128, 6, activation='relu')(inputs)
        x = keras.layers.LSTM(32, return_sequences=False)(x)
        x = Dense(16, init='uniform', activation='relu')(x)
        outputs = Dense(layers[2], init='uniform', activation='relu')(x)
        return keras.models.Model(inputs=inputs, outputs=outputs)
    ~~~
2. **Dimensions Explored:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents22}  
    * __Loss__: MAE, MSE; Lambdas  
    * __Normalization__: MinMax, Window, Standardization  
    * __Task__: Regression vs Classification  
    * __Models__: LSTM, Seq2Seq, Linear, CNN, DNNs (Deep vs Shallow)  
    * __Features__: OHLCV, Moving Averages, Indicators  
    * __Extra Data__: Other Companies, Generated  
    * Integrating predictions for Low, High, Volume, Open  
    * Training on the validation set vs not  

***

## Findings
{: #content3}

1. **Regularization:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents31}  
    * Regularization on the dense kernel strongly affects fitting and causes exploding gradients. Yet, removing it yields much worse results for 'gamble'.  
    * Smaller learning rate with smaller regularization yields stable training (LSTM-32, regs=[.00005, .0000001], lr=.001, epochs=3k).  
    * More regularization (dropout + kernel-reg) > less regularization.  
    * Increasing recurrent dropout wasn't helpful.  
    * __Best__: LSTM-22 with recurrent dropout .2, plus Dense-16 with __no__ kernel regularization.  
2. **Normalization:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents32}  
    Window-Norm > MinMax-Norm. Standardization is not bad at all (best of both worlds).  
3. **Features:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents33}  
    * Volume, Close > Open, Close  
    * Volume, Close > Open, Volume, Close  
    * Open, Volume, Close > Open, High, Low, Close  

    A later comparison ranked them differently:  

    | Features | Result |
    |---|---|
    | Close | good (.88) |
    | High, Low, Open, Volume, Close | good (.87) |
    | Volume, Close | bad (.15) |
    | all | fine (.10), but overfits on sells/buys |
    | High, Low, Open, Close | bad (0.00010672), overfits quickly |

4. **Recurrent Dropout vs Validation-in-Train (predicting Open):**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents34}  
    * __Recurrent dropout__: causes fast descent but overfitting.  
    * __Validation-in-train__: makes it very hard to find the minima (the monitored value isn't easily correlated).  
    * __Both__: fast descent and overfitting, but the monitored value is correlated again.  
5. **Validation and Thresholds:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents35}  
    * The trend is similar between validation and testing datasets.  
    * It is important to have not just high accuracy, but also (and mainly) a low loss on validation.  
    * The optimal thresholds are usually very similar, and tend to be < .5.  
    * It is more important to be able to predict the "buys" (c=1) than the "sells" (c=0).  
6. **Ensembles:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents36}  
    * In any network, the bias can be reduced at the cost of increased variance.  
    * In a group of networks, the variance can be reduced at no cost to bias.  

***

## Ideas and Open Questions
{: #content4}

1. **Next Experiments:**{: style="color: SteelBlue"}{: .bodyContents4 #bodyContents41}  
    * Augment the data with other similar companies; test transfer learning between (correlated?) companies.  
    * For classification, change the threshold value and make more classes (hard buy/sell).  
    * Compare regression vs classification models, and linear vs deep classification models.  
    * Create criteria for testing what a model does well (e.g. correlated with the optimum but not the target).  
    * Automatic hyperparameter tuning (AutoML, Hyperas); an ensemble for one stock.  
    * Train on the full dataset for real-time testing, then trade on paper with Alpaca.  
2. **Market Crashes:**{: style="color: SteelBlue"}{: .bodyContents4 #bodyContents42}  
    * Analyze the companies that dipped the most with the market (correlation with S&P 500, Nasdaq, Dow), and pick the ones that dipped the least.  
    * Analyze the average time and percentage decrease of a company or market during a crash, to find the best time for a stop-loss.  
3. **Volatility:**{: style="color: SteelBlue"}{: .bodyContents4 #bodyContents43}  
    * What is the role of volatility in trading? Can we use it in ML?  
    * Describe the [VIX](https://en.wikipedia.org/wiki/VIX) and [IVX](https://en.wikipedia.org/wiki/IVX) indices, quantitatively and qualitatively.  
    * Calculate the volatility of a stock over N periods, both historical and implied.  
    * What is "volatility trading", and what strategies does it use?  
    * Can we use the Black–Scholes model?  
    * What is the role of the Kalman Filter in estimating time-series statistics?  
4. **Resources:**{: style="color: SteelBlue"}{: .bodyContents4 #bodyContents44}  
    * [Predicting Stock Prices Using LSTM (paper)](https://www.researchgate.net/publication/327967988_Predicting_Stock_Prices_Using_LSTM)  
    * [SimFin Tutorial 01 - Basics: Download Data (git)](https://github.com/SimFin/simfin-tutorials/blob/master/01_Basics.ipynb)  
    * [SimFin Tutorial 04 - Signals (git)](https://github.com/SimFin/simfin-tutorials/blob/master/04_Signals.ipynb)  
    * [Deep Trading (git)](https://github.com/Rachnog/Deep-Trading)  
    * [Journal of Forecasting paper, 1998](https://onlinelibrary.wiley.com/doi/abs/10.1002/%28SICI%291099-131X%28199801%2917%3A1%3C59%3A%3AAID-FOR676%3E3.0.CO%3B2-H)  
