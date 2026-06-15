# linear regression from scratch

i kept using `LinearRegression()` from sklearn without really knowing what it does inside, so i built it myself with just **numpy** to actually understand it. this is a teaching-style notebook — it walks through the model, the loss, and gradient descent step by step, then checks my version against scikit-learn to prove it's right.

if you're learning ML, this is a good one to get properly, because almost everything else (logistic regression, neural nets) is the same idea with extra stuff on top: **model → loss → gradient descent**.

## what the notebook covers

1. make fake data where i know the true answer (slope 2.5, intercept 7) so i can check the model
2. the model — `ŷ = w·x + b`
3. the loss — mean squared error, and why we square the errors
4. gradient descent — the actual learning, with the gradients derived
5. watching the loss curve go down as it trains
6. un-scaling the parameters back to real units
7. plotting the fitted line over the data
8. comparing my result to sklearn (they match exactly)

## the result

my from-scratch version and sklearn land on the **same** slope and intercept — so it works, and you can see sklearn's `LinearRegression` isn't magic, it's just this.

## run it

```bash
git clone https://github.com/akmaltoyirov42-spec/linear-regression-from-scratch.git
cd linear-regression-from-scratch
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

everything is self-contained (the data is generated in the notebook), so it just runs.

## what's next

- do the same from-scratch treatment for **logistic regression** (classification)
- add **multiple features** (so `w` becomes a vector and it's proper matrix math)
- show what happens with a **bad learning rate** (too big = blows up, too small = crawls) as a teaching example
- add **L2 regularization** and show how it shrinks the weights
