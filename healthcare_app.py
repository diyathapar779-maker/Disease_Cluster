import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
st.set_page_config(page_title='Healthcare Analyzer',page_icon="🩺",layout='wide')
st.title("🏥Healthcare Comorbidity & Prescription Pattern Analyzer")
st.write("An Unsupervised Learning Dashboard " "for analyzing medical conditions and prescription patterns.")
st.divider()
st.sidebar.title('Navigation')
page=st.sidebar.selectbox('Select Page',['Overview','Cluster Analysis','Medical Condition','Medication Analysis'])

csv_files=["healthcare_dataset.csv"]
if csv_files:
    df=pd.read_csv(csv_files[0])
    cluster_df=pd.read_csv("clustered_healthcare.csv")
    if page=="Overview":
        st.subheader("Healthcare Dataset Overview")
        st.success(f"Dataset loaded successfully!")
        st.write("Dataset Shape:", df.shape)
        st.write("Dataset Preview")
        st.dataframe(df.head(10))
        st.divider()
        st.subheader("Medical Condition Distribution")
        condition_counts=df['Medical Condition'].value_counts()
        fig, ax = plt.subplots(figsize=(8,6))
        ax.pie(condition_counts.values,labels=condition_counts.index,autopct="%1.1f%%",startangle=90)
        ax.set_title("Distribution of Medical Conditions")
       
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Healthcare Overview")
        col1,col2,col3,col4=st.columns(4)
        with col1:
            st.metric("Total Patients",len(df))
        with col2:
            st.metric("Average Age",round(df['Age'].mean(),1))
        with col3:
            st.metric("Medical Conditions",df['Medical Condition'].nunique())
        with col4:
            st.metric("Medications",df['Medication'].nunique())
    if page=="Cluster Analysis":

        st.subheader("Medical Condition Distribution Across Clusters")
        cluster_condition=pd.crosstab(cluster_df["Cluster"],cluster_df["Medical Condition"],normalize='index')*100
        fig,ax=plt.subplots(figsize=(10,5))
        sns.heatmap(cluster_condition,annot=True,fmt=".2f",cmap="coolwarm",ax=ax)
        ax.set_title("Medical Condition Distribution Across Clusters")
        ax.set_xlabel("Medical Condition")
        ax.set_ylabel("Cluster")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Medication Distribution Across Clusters")
        cluster_medication=pd.crosstab(cluster_df["Cluster"],cluster_df["Medication"],normalize="index")*100
    
        fig,ax=plt.subplots(figsize=(10,5))
        sns.heatmap(cluster_medication,annot=True,fmt=".2f",cmap="coolwarm",ax=ax)
        ax.set_title("Medication Distribution Across Clusters")
        ax.set_xlabel("Medication")
        ax.set_ylabel("Cluster")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Age Distribution Across Clusters")
        fig,ax=plt.subplots(figsize=(10,5))
        sns.boxplot(x="Cluster",y="Age",data=cluster_df,ax=ax)
        ax.set_title("Age Distribution Across Clusters")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Age")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Average Age Across Clusters")
        avg_age=cluster_df.groupby("Cluster")["Age"].mean()
        fig,ax=plt.subplots(figsize=(8,5))
        bars=ax.bar(avg_age.index.astype(str),avg_age.values,color=sns.color_palette("Blues",len(avg_age)))
        ax.set_title("Average Age Across Clusters")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Average Age")
        ax.bar_label(bars,fmt="%.1f",padding=3)
        st.pyplot(fig)
        plt.close(fig)
    if page=="Medical Condition":
        st.subheader("Medical Condition Analysis")
        condition_counts=df["Medical Condition"].value_counts()
        fig,ax=plt.subplots(figsize=(9,6))
        ax.pie(condition_counts.values,labels=condition_counts.index,autopct="%1.1f%%",startangle=90)
        ax.set_title("Distribution of Medical Conditions")
        st.pyplot(fig)
        plt.close(fig)

    elif page=="Medication Analysis":
        st.subheader("Medication Analysis")
        medication_counts=df["Medication"].value_counts()
        fig,ax=plt.subplots(figsize=(9,6))
        ax.pie(medication_counts.values,labels=medication_counts.index,autopct="%1.1f%%",startangle=90)
        ax.set_title("Distribution of Medications")
        st.pyplot(fig)
        plt.close(fig)
   

else:
    st.warning("Please add your healthcare CSV file.")
