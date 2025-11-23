import plotly.express as px
import plotly.utils
import json
import folium
import pandas as pd

def create_price_dist(df):
    """
    REPLACED: Previously a Histogram, now a Box Plot.
    Box plots handle outliers better and show price ranges (min, median, max)
    grouped by Room Type, which is more actionable for hosts.
    """
    if df.empty or 'price' not in df.columns:
        return "{}"
    
    # Filter extreme outliers just for the chart (keep focus on the 99% of listings)
    # Listings > $1500 usually skew charts into unreadability
    plot_df = df[df['price'] < 1500]
    
    if 'room_type' in plot_df.columns:
        fig = px.box(plot_df, 
                     x='room_type', 
                     y='price', 
                     title='Price Ranges by Room Type (Median & Quartiles)',
                     color='room_type',
                     color_discrete_sequence=px.colors.qualitative.Bold)
    else:
        # Fallback if room_type missing
        fig = px.box(plot_df, y='price', title='Price Range Distribution')

    # Update layout to be cleaner
    fig.update_layout(
        yaxis_title="Price ($)",
        xaxis_title="Room Type",
        showlegend=False
    )
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_neighborhood_price(df):
    if df.empty or 'neighborhood' not in df.columns:
        return "{}"
        
    # Group by neighborhood and get average price
    avg_price = df.groupby('neighborhood')['price'].mean().reset_index()
    # Sort and take top 15
    avg_price = avg_price.sort_values('price', ascending=False).head(15)
    
    fig = px.bar(avg_price, 
                 x='neighborhood', 
                 y='price', 
                 title='Top 15 Most Expensive Neighborhoods', 
                 color='price', 
                 color_continuous_scale='Viridis')
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_room_type_pie(df):
    if df.empty or 'room_type' not in df.columns:
        return "{}"
        
    fig = px.pie(df, names='room_type', title='Market Share by Room Type', hole=0.4)
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_map(df):
    if df.empty or 'latitude' not in df.columns:
        return "<b>No Location Data Available</b>"
        
    # Center map on the average location
    center_lat = df['latitude'].mean()
    center_lon = df['longitude'].mean()
    
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11)
    
    # Use a subset to keep map fast (first 200 listings)
    subset = df.head(200)
    
    for _, row in subset.iterrows():
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=4,
            popup=f"${row['price']}",
            color="#FF5A5F",
            fill=True,
            fill_color="#FF5A5F",
            fill_opacity=0.7
        ).add_to(m)
    
    return m._repr_html_()