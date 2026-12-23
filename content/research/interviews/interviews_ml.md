---
layout: NotesPage
title: ML Interviews
permalink: /interviews_ml
prevLink: /work
---

<div markdown="1" class = "TOC">
# Table of Contents

  * [Questions](#content1)
  {: .TOC1}
  * [SECOND](#content2)
  {: .TOC2}
  * [THIRD](#content3)
  {: .TOC3}
<!--   * [FOURTH](#content4)
  {: .TOC4}
  * [FIFTH](#content5)
  {: .TOC5}-->
  * [ML System Design](#content6)
  {: .TOC6}
</div>

***
***

## Questions
{: #content1}

1. **General Questions:**{: style="color: SteelBlue"}{: .bodyContents1 #bodyContents11}  
    1. What is the difference between inductive machine learning and deductive machine learning?  
    2. How will you know which machine learning algorithm to choose for your classification problem?  
    3. Mention the difference between Data Mining and Machine learning?  
    4. What is ‘Overfitting’ in Machine learning?  
    5. Why overfitting happens?  
    6. How can you avoid overfitting?  
    7. Is rotation necessary in PCA? If yes, Why? What will happen if you don’t rotate the components?  
    8. You are given a data set. The data set has missing values which spread along 1 standard deviation from the median. What percentage of data would remain unaffected? Why?  
    9. Why is Naïve Bayes machine learning algorithm naïve?  
    10. How will you explain machine learning in to a layperson?  
    11. What is inductive machine learning?  
    12. What are the different Algorithm techniques in Machine Learning?  
    13. List out some important methods of reducing dimensionality.  
    14. Explain prior probability, likelihood and marginal likelihood in context of naïve Bayes algorithm?  
    15. What are the three stages to build the hypotheses or model in machine learning?  
    16. What is the standard approach to supervised learning?  
    17. What is ‘Training set’ and ‘Test set’?  
    18. List down various approaches for machine learning?  
    19. How to know that your model is suffering from low bias and high variance. Which algorithm should you use to tackle it? Why?  
    20. How is kNN different from kmeans clustering?  
    21. Name some feature extraction techniques used for dimensionality reduction.  
    22. List some use cases where classification machine learning algorithms can be used.  
    23. What kind of problems does regularization solve?  
    24. How much data will you allocate for your training, validation and test sets?  
    25. Which one would you prefer to choose – model accuracy or model performance?  
    26. What is the most frequent metric to assess model accuracy for classification problems?  
    27. Describe some popular machine learning methods.  
    28. What is not Machine Learning?  
    29. Explain what is the function of ‘Unsupervised Learning’?  
    30. When will you use classification over regression?  
    31. How will you differentiate between supervised and unsupervised learning? Give few examples of algorithms for supervised learning?  
    32. Explain the tradeoff between bias and variance in a regression problem.  
    33. What is linear regression? Why is it called linear?  
    34. How does the variance of the error term change with the number of predictors, in OLS?  
    35. Do we always need the intercept term? When do we need it and when do we not?  
    36. How interpretable is the given machine learning model?  
    37. What will you do if training results in very low accuracy?  
    38. Does the developed machine learning model have convergence problems?  
    39. Which tools and environments have you used to train and assess machine learning models?  
    40. How will you apply machine learning to images?  
    41. What is collinearity and what to do with it?  
    42. How to remove multicollinearity?  
    43. What is overfitting a regression model? What are ways to avoid it?  
    44. What is loss function in a Neural Network?  
    45. Explain the difference between MLE and MAP inference.  
    46. What is boosting?  
    47. If the gradient descent does not converge, what could be the problem?  
    48. How will you check for a valid binary search tree?  
    49. How to check if the regression model fits the data well?  
    50. Describe some of the different splitting rules used by different decision tree algorithms.  

2. **Questions with Notes:**{: style="color: SteelBlue"}{: .bodyContents1 #bodyContents12}  
    __What is the difference between Supervised and Unsupervised learning?__{: style="color: red"}  

    __What is the difference between generative and discriminative model?__{: style="color: red"}  

    __What are the different modeling approaches used in density estimation for generative models?__{: style="color: red"}  
        Implicit Density
        Explicit Density

    __What are the different models used in density estimation for generative models?__{: style="color: red"}  



    __RNN as a Language Model:__{: style="color: red"}  
        During training time, with tasks like language modeling, an RNN is trained using maximum likelihood to predict the next token in the sequence conditioned on tokens emitted thus far. As a result, if we prime the RNN with some initial tokens, we can continue to unroll the conditional distributions of generating the next token (which makes sense since they multiply out to one giant joint distribution), and we’ve now generated text!

    __Language Model__{: style="color: red"}  
        A Language Model is a statistical model that computes a probability distribution over sequences of words.

    __Does RNN model the probability of a sequence of words directly? How about Naive Bayes?__{: style="color: red"}  
        Yes, No

    __What is the vanishing gradient problem?__{: style="color: red"}  

    __How to solve it?__{: style="color: red"}  

    __How about Gradient Exploding?__{: style="color: red"}  
        Exploding Gradients:
            Truncated BPTT
            Clip gradients at threshold
            RMSprop to adjust learning rate
        Vanishing Gradient:
            Harder to detect
            Weight initialization
            ReLu activation functions
            RMSprop
            LSTM, GRUs

    __What assumption for backprop is broken due to the vanishing/exploding gradient problems?__{: style="color: red"}  
        The locality assumption of backprop

***

## SECOND
{: #content2}

<!-- 1. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents21}

2. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents22}

3. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents23}

4. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents24}

5. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents25}

6. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents26}

7. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents27}

8. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents28}
 -->

***

## THIRD
{: #content3}

<!-- 1. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents31}

2. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents32}

3. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents33}

4. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents34}

5. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents35}

6. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents36}

7. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents37}

8. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents3 #bodyContents38}
 -->

***

## ML System Design
{: #content6}

[ML System Design (NG)](https://www.youtube.com/watch?v=HREeLryOh4Q)  
<br>

1. **ML System Design (NG) - Summary:**{: style="color: SteelBlue"}{: .bodyContents6 #bodyContents61}  
    __Problem:__ Spam Classification  
    __Task:__ Build a Spam Classifier  

    1. __How to spend your time to lower the systems error:__  
        * Collect lots of data
        * Develop Sophisticated Features based on email routing information (from email header)
        * Develop Sophisticated Features for message body ("deal" vs "Deals", etc.)  
        * Develop Sophisticated algorithm for misspellings ("Med1cine", "M0rtgage" etc.)  
        <p class="message">Tip: List all of your options for this category. Brainstorm then systematically select/prioritize.</p>  

    __Recommended Approach:__{: style="color: red"}  
    {: #lst-p}
    * Start with a simple algorithm that you can implement quickly. Implement it and test it on your cross-validation data.
    * Plot learning curves to decide if more data, more features, etc. are likely to help.
    * Error analysis: Manually examine the examples (in cross validation set that your algorithm made errors on. See if you spot any systematic trend in what type of examples it is making errors on.  



<!-- 2. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents6 #bodyContents62}

3. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents6 #bodyContents63}

4. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents6 #bodyContents64}

5. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents6 #bodyContents65}

6. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents6 #bodyContents66}

7. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents6 #bodyContents67}

8. **Asynchronous:**{: style="color: SteelBlue"}{: .bodyContents6 #bodyContents68}
 -->


***
***
***

__Notes:__{: style="color: red"}  
{: #lst-p}
* [ML System Design (NG)](https://www.youtube.com/watch?v=HREeLryOh4Q)  
