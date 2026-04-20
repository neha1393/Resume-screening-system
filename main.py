print("Resume screening system has started...")
# step-1 : cleaning of job description
#list of common stop words to remove from the job description
stop_words = ["we", "are", "for", "a", "and", "with", "of", "the", "to", "in"]
#read the job description from a text file
with open("job_description.txt","r") as file:
    job_description=file.read()
#convert the job description to lowercase
job_description=job_description.lower()
#remove punctuation from the job description
job_description=job_description.replace(",","").replace(".","").replace(";","").replace(":","")
#Split the job description into words
job_words=job_description.split()
#remove stop words from the job description
job_words=[word for word in job_words if word not in stop_words]
print("Filtered Job Keywords :")
print(job_words)
# -----------------------------------------
# VERSION 1: KEYWORD MATCHING METHOD
# -----------------------------------------
import os
#cleaning of resumes
resume_folder="Resumes"
#total number of keywords in the job description
Total_keywords=len(job_words)
#store scores for each resume in a dictionary
resume_scores={}
for filename in os.listdir(resume_folder):
    if filename.endswith(".txt"):
        with open(os.path.join(resume_folder,filename),"r") as file:
            resume_text=file.read().lower()
            resume_text=resume_text.replace(",","")
            resume_words=resume_text.split()
            #calculate the number of matching keywords
            match_count=0
            for word in job_words:
                if word in resume_words:
                    match_count+=1
            #claculate the percentage match score
            match_percentage=(match_count/Total_keywords)*100
            #print(f"{filename} Match percentage : {match_percentage}%")
            #store the match percentage in the dictionary`
            resume_scores[filename]=match_percentage
#sort the resumes based on match percentage in descending order
sorted_resumes=sorted(resume_scores.items(),key=lambda x:x[1],reverse=True)
print("\nResume ranking:")
rank=1
for resume,score in sorted_resumes:
    print(f"{rank}. {resume} - Match Percentage: {score:.2f}%")
    rank+=1
    
# -----------------------------------------
# VERSION 2: NLP METHOD (TF-IDF)
# -----------------------------------------

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

#combine job description and resumes for vectorization
resume_texts = []
resume_names = []

for filename in os.listdir(resume_folder):
    if filename.endswith(".txt"):
        with open(os.path.join(resume_folder, filename), "r") as file:
            text = file.read().lower()
            text = text.replace(",", "").replace(".", "").replace(";", "").replace(":", "")
            resume_texts.append(text)
            resume_names.append(filename)
#add job description to the list of texts
documents = [job_description] + resume_texts
vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)
similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])
resume_scores = {}

for i in range(len(resume_names)):
    score = similarity_scores[0][i] * 100
    resume_scores[resume_names[i]] = score
#sort the resumes based on cosine similarity score
sorted_resumes = sorted(resume_scores.items(), key=lambda x: x[1], reverse=True)

print("\nResume Ranking (TF-IDF Method):")

rank = 1
for resume, score in sorted_resumes:
    print(f"{rank}. {resume} - Match Percentage: {score:.2f}%")
    rank += 1