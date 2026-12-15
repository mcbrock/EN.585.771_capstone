'''
Script Purpose: This is a function to help make default components bigger/smaller
Author: Mayalen Brock
'''

import streamlit as st

def change_style(selector, font_size="20px",
                 font_color="inherit",
                 font_weight="normal",
                 font_family="inherit"):

    st.markdown(f"""
        <style>
        {selector} {{
            font-size: {font_size};
            color: {font_color};
            font-weight: {font_weight};
            font-family: {font_family};
        }}
        </style>
    """, unsafe_allow_html=True)