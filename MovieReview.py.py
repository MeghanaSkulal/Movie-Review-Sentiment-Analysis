#!/usr/bin/env python
# coding: utf-8

# 

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# In[3]:


sns.set_style("whitegrid")


# In[4]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive.zip")
df


# df.head()

# In[6]:


df.shape


# In[7]:


df.info()


# In[8]:


df.isnull().sum()


# In[9]:


df['review_length']=df['review'].apply(len)


# In[10]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="sentiment",y="review_length")
plt.title("movie review")
plt.xlabel("sentiment")
plt.ylabel("review length")
plt.show()


# In[ ]:





# In[12]:


plt.figure(figsize=(8,5))
sns.countplot(data=df,x="sentiment")
plt.title("movie review")
plt.xlabel("sentiment")
plt.ylabel("review length")
plt.show()


# In[13]:


sns.histplot(df["review_length"])                          


# In[16]:


plt.figure(figsize=(8,5))
plt.scatter(data=df,x="sentiment",y="review_length")
plt.title("movie review")
plt.xlabel("sentiment")
plt.ylabel("review length")
plt.show()


# In[ ]:





# In[ ]:





# In[ ]:




