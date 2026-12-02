#!/usr/bin/env python
# coding: utf-8

# # Step 1 - Understand the Problem
# 
# | Question | Answer |
# |---|---|
# | Target (what we predict) | The sentiment of the movie review |
# | Task | Classification - 2 categories (Binary Classification) |
# | Features (clues) | Words and sentences in the movie review |
# | Measure | Accuracy, Precision, Recall and F1-score |
# | User | Movie viewers, review platforms and movie recommendation systems that want to identify positive or negative movie opinions |

# -----
# # step2 - import and load libraries

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

sns.set_style("whitegrid")


# In[17]:


df = pd.read_csv("C:\\Users\\Dell\\Downloads\\archive.zip")
print("Dataset rows and columns:", df.shape)
df.head()


# In[ ]:





# ---
# ## Step3 - Explore the data

# In[18]:


df.info()
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate values:")
print(df.duplicated().sum())


# In[5]:


print(df["sentiment"].value_counts())


# In[6]:


df["sentiment"].value_counts().plot(kind="bar",title="Number of Positive and Negative Reviews")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.show()


# In[26]:


df['review_length']=df['review'].apply(len)


# In[27]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="sentiment",y="review_length")
plt.title("movie review")
plt.xlabel("sentiment")
plt.ylabel("review length")
plt.show()


# In[25]:


df["sentiment_num"] = df["sentiment"].map({"positive": 1,"negative": 0})
print(df["sentiment_num"].value_counts())


# In[20]:


from sklearn.feature_extraction.text import CountVectorizer

for sentiment in df["sentiment"].unique():
    cv = CountVectorizer(stop_words="english",max_features=10)
    cv.fit(df.loc[df["sentiment"] == sentiment, "review"])
    print(f"{sentiment:10s}: "+ ", ".join(cv.get_feature_names_out()))


# ---
# # Step-4 Clean the data

# In[ ]:





# In[15]:


df = df.drop_duplicates(subset="review")
print("Dataset after removing duplicates:", df.shape)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
df["clean_text"] = df["review"].apply(clean_text).
df[["review", "clean_text", "sentiment"]].head()


# In[ ]:





# In[ ]:




