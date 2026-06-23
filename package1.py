import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta


st.set_page_config(page_title="Portfolio Optimization System", layout="wide")



def fetch_stock_data(tickers, start_date, end_date):


    try:

        data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)
        


        if data.empty:

            st.error("No data retrieved. Please check tickers or date range.")
            return None
        
        
        if 'Adj Close' in data.columns:
            return data['Adj Close']
        
        elif 'Close' in data.columns:
            st.warning("'Adj Close' not found, using 'Close' prices instead.")
            return data['Close']
        
        else:
            st.error("No 'Adj Close' or 'Close' columns in data. Please check tickers or data source.")
            return None


    except Exception as e:
        st.error(f"Error fetching data: {str(e)}. Please verify tickers, date range, or internet connection.")
        return None




def calculate_metrics(data, annual_factor=252):

    returns = data.pct_change().dropna() 

    expected_returns = returns.mean() * annual_factor
    cov_matrix = returns.cov() * annual_factor
    return expected_returns, cov_matrix, returns



def portfolio_performance(weights, returns, cov_matrix, risk_free_rate=0.01):

    portfolio_return = np.sum(returns * weights) * 252
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * 252, weights)))
    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility

    return portfolio_return, portfolio_volatility, sharpe_ratio



def negative_sharpe_ratio(weights, returns, cov_matrix, risk_free_rate):
    """
    Negative Sharpe Ratio to minimize during optimization.
    """

    return -portfolio_performance(weights, returns, cov_matrix, risk_free_rate)[2]



def check_sum(weights):
    """
    Constraint for optimization: weights sum to 1.
    """

    return np.sum(weights) - 1



def optimize_portfolio(returns, cov_matrix, risk_free_rate=0.01):

    num_assets = len(returns)
    bounds = tuple((0, 1) for _ in range(num_assets))
    constraints = ({'type': 'eq', 'fun': check_sum})
    initial_guess = num_assets * [1. / num_assets]
    
    result = minimize(
        negative_sharpe_ratio,
        initial_guess,
        args=(returns, cov_matrix, risk_free_rate),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )


    if not result.success:
        st.warning("Optimization failed. Using equal weights.")
        return initial_guess, portfolio_performance(initial_guess, returns, cov_matrix, risk_free_rate)
    
    optimal_weights = result.x
    opt_return, opt_volatility, opt_sharpe = portfolio_performance(optimal_weights, returns, cov_matrix, risk_free_rate)

    return optimal_weights, (opt_return, opt_volatility, opt_sharpe)




def generate_efficient_frontier(returns, cov_matrix, num_portfolios=100):

    results = []
    weights_record = []
    num_assets = len(returns)
    
    for _ in range(num_portfolios):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)
        portfolio_return, portfolio_volatility, _ = portfolio_performance(weights, returns, cov_matrix)
        results.append([portfolio_return, portfolio_volatility])
        weights_record.append(weights)
    
    results = np.array(results)

    return results[:, 0], results[:, 1], weights_record




def main():
    st.title("Portfolio Optimization System")
    st.write("Based on Harry Markowitz's Mean-Variance Theory")
    st.sidebar.header("Portfolio Configuration")
    
    # Input for stock tickers
    ticker_input = st.sidebar.text_input("Enter stock tickers (comma-separated, e.g., AAPL,MSFT,GOOGL)", "AAPL,MSFT,GOOGL")
    tickers = [ticker.strip().upper() for ticker in ticker_input.split(",")]
    
    # Date range selection
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=365*2)  # Default to 2 years
    start_date = st.sidebar.date_input("Start Date", start_date)
    end_date = st.sidebar.date_input("End Date", end_date)
    
    # Risk-free rate
    risk_free_rate = st.sidebar.slider("Risk-Free Rate (%)", 0.0, 5.0, 1.0) / 100
    
    # Fetch data button
    if st.sidebar.button("Optimize Portfolio"):
        if not tickers or len(tickers) < 2:
            st.error("Please enter at least two valid stock tickers.")
            return
        
        # Fetch stock data
        data = fetch_stock_data(tickers, start_date, end_date)
        if data is None:
            return
        


        # Calculate metrics
        expected_returns, cov_matrix, returns = calculate_metrics(data)
        

        # Optimize portfolio
        optimal_weights, (opt_return, opt_volatility, opt_sharpe) = optimize_portfolio(expected_returns, cov_matrix, risk_free_rate)
        


        # Display results
        st.header("Optimization Results")
        st.subheader("Optimal Portfolio")
        col1, col2 = st.columns(2)
        

        with col1:
            st.write("**Portfolio Metrics**")
            st.write(f"Expected Annual Return: {opt_return*100:.2f}%")
            st.write(f"Annual Volatility: {opt_volatility*100:.2f}%")
            st.write(f"Sharpe Ratio: {opt_sharpe:.2f}")
        


        with col2:
            st.write("**Portfolio Weights**")
            weights_df = pd.DataFrame({
                "Asset": tickers,
                "Weight (%)": [w*100 for w in optimal_weights]
            })
            fig = px.pie(weights_df, values="Weight (%)", names="Asset", title="Portfolio Allocation")
            st.plotly_chart(fig)
        


        # Correlation matrix
        st.subheader("Asset Correlation Matrix")
        fig, ax = plt.subplots()
        sns.heatmap(returns.corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)
        


        # Efficient Frontier
        st.subheader("Efficient Frontier")
        portfolio_returns, portfolio_volatilities, _ = generate_efficient_frontier(expected_returns, cov_matrix)
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=portfolio_volatilities*100,
            y=portfolio_returns*100,
            mode="markers",
            name="Portfolios",
            marker=dict(size=5)
        ))


        fig.add_trace(go.Scatter(
            x=[opt_volatility*100],
            y=[opt_return*100],
            mode="markers",
            name="Optimal Portfolio",
            marker=dict(size=15, color="red", symbol="star")
        ))

        fig.update_layout(
            title="Efficient Frontier",
            xaxis_title="Volatility (%)",
            yaxis_title="Expected Return (%)",
            showlegend=True
        )
        st.plotly_chart(fig)
        


        # Historical returns
        st.subheader("Historical Daily Returns")
        fig = px.line(returns, title="Daily Returns of Assets")
        st.plotly_chart(fig)


if __name__ == "__main__":
    main()