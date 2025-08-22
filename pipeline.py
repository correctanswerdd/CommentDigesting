import pandas as pd
import ollama
import chromadb
import numpy as np
from tqdm import tqdm
from sklearn.cluster import KMeans
import pickle
import random
import matplotlib.pyplot as plt
import matplotlib
from sklearn.cluster import OPTICS
from sklearn.preprocessing import normalize
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import HDBSCAN
import hdbscan
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import pairwise_distances, cosine_similarity
import re
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.metrics import davies_bouldin_score

import sacrebleu
from rouge_score import rouge_scorer
import bert_score

# hide the loading messages
import logging
import transformers
transformers.tokenization_utils.logger.setLevel(logging.ERROR)
transformers.configuration_utils.logger.setLevel(logging.ERROR)
transformers.modeling_utils.logger.setLevel(logging.ERROR)


def run_hdbscan(embeddings, documents, min_cluster_size=2, min_samples=10, pcan=50):

    X = StandardScaler().fit_transform(embeddings)

    pca = PCA(n_components=pcan, random_state=42)
    reduced_embeddings = pca.fit_transform(X)

    hdbscan_model = HDBSCAN(min_samples=min_samples, min_cluster_size=min_cluster_size, metric='cosine')
    labels = hdbscan_model.fit_predict(reduced_embeddings)
    group_labels = set(labels)

    data = {"document":[], "cluster": []}
    data["document"] = documents
    data["cluster"] = labels
    df = pd.DataFrame.from_dict(data)
    df.to_csv("result_hdbscan.csv", index=False)

    document_clusters = []
    embedding_avg_clusters = []
    embedding_avg_clusters_reduced = []
    embedding_clusters = []
    for k in group_labels:
        cluster = [documents[i] for i, x in enumerate(labels) if x == k]
        document_clusters.append(cluster)
        
        cluster_embed = [embeddings[i] for i, x in enumerate(labels) if x == k]
        avg_embed = list(np.mean(cluster_embed, axis=0))
        embedding_avg_clusters.append(avg_embed)
        embedding_clusters.append(cluster_embed)

        embedding_avg_clusters_reduced.append(list(np.mean([reduced_embeddings[i] for i, x in enumerate(labels) if x == k], axis=0)))

    return document_clusters, embedding_clusters, embedding_avg_clusters_reduced


def top_query(document_clusters, embedding_clusters, genuine_cls, topn=3):

    query_result = []
    genuine_comments = []

    for i in range(len(document_clusters)-1):
        doc_in_cluster = document_clusters[i]
        embed_in_cluster = embedding_clusters[i]
        avg_embed = list(np.mean(embed_in_cluster, axis=0))
        
        if i not in genuine_cls:
            client = chromadb.Client()
            collection = client.create_collection(name=f"cluster_{i}")

            for j in tqdm(range(len(doc_in_cluster))):
                collection.add(
                ids=[str(j)],
                embeddings=[list(embed_in_cluster[j])],
                documents=[doc_in_cluster[j]]
            )
            
            results = collection.query(
                query_embeddings=[avg_embed],
                n_results=topn,
                include=['documents', 'embeddings']
            )

            query_result.append(results['documents'][0])
        else:
            genuine_comments.extend(doc_in_cluster)
    genuine_comments.extend(document_clusters[-1])
    query_result.append(genuine_comments)
    return query_result


def run_optics(embeddings, documents, min_samples=10, xi=0.05, min_cluster_size=0.05):
    X = StandardScaler().fit_transform(embeddings)
    pca = PCA(n_components=50)
    reduced_embeddings = pca.fit_transform(X)

    optics_model = OPTICS(min_samples=min_samples, xi=xi, metric='cosine')
    optics_model.fit(reduced_embeddings)

    reachability = optics_model.reachability_[optics_model.ordering_]
    labels = optics_model.labels_[optics_model.ordering_]
    group_labels = list(set(labels))

    document_clusters = []
    embedding_avg_clusters = []
    embedding_avg_clusters_reduced = []
    embedding_clusters = []
    data = {"document":[], "cluster": []}
    for k in group_labels:
        cluster = [documents[i] for i, x in enumerate(optics_model.labels_) if x == k]
        document_clusters.append(cluster)
        embedding_avg_clusters_reduced.append(list(np.mean([reduced_embeddings[i] for i, x in enumerate(labels) if x == k], axis=0)))
        
        cluster_embed = [embeddings[i] for i, x in enumerate(labels) if x == k]
        avg_embed = list(np.mean(cluster_embed, axis=0))
        embedding_avg_clusters.append(avg_embed)
        embedding_clusters.append(cluster_embed)
    
    data["document"] = documents
    data["cluster"] = optics_model.labels_
    
    df = pd.DataFrame.from_dict(data)
    df.to_csv("result_optics.csv", index=False)

    return document_clusters, embedding_clusters, embedding_avg_clusters_reduced


def run_kmeans(embeddings, documents, n_clusters=8, pcan=50):
    X = normalize(embeddings) 
    pca = PCA(n_components=pcan)
    reduced_embeddings = pca.fit_transform(X)

    kmeans_model = KMeans(n_clusters=n_clusters)
    labels = kmeans_model.fit_predict(reduced_embeddings)

    group_labels = set(labels)
    document_clusters = []
    document_clusters = []
    embedding_avg_clusters = []
    embedding_avg_clusters_reduced = []
    embedding_clusters = []

    for k in group_labels:
        cluster = [documents[i] for i, x in enumerate(labels) if x == k]
        document_clusters.append(cluster)
        embedding_avg_clusters_reduced.append(list(np.mean([reduced_embeddings[i] for i, x in enumerate(labels) if x == k], axis=0)))

        cluster_embed = [embeddings[i] for i, x in enumerate(labels) if x == k]
        avg_embed = list(np.mean(cluster_embed, axis=0))
        embedding_avg_clusters.append(avg_embed)
        embedding_clusters.append(cluster_embed)
    
    data = {
        "document": documents,
        "cluster": labels
    }

    df = pd.DataFrame.from_dict(data)
    df.to_csv("result_kmeans.csv", index=False)

    return document_clusters, embedding_clusters, embedding_avg_clusters_reduced


def llm_summary(document_clusters, llm="llama3.1:latest"):
    few_shot_prompt_spam = """
        # <|system|> 
        You will receive a list of public comments on net neutrality. 
        These comments have significant overlap in syntactic structure, grammatical features, the level of formality and the specificity of the vocabulary, indicating a template was used.
        Your task is to summarize the spam template used. 
        # Example 1
        # <|user|> Here are the comments:
        Comment 0: FCC: … Individuals, not the FCC Enforcement Bureau, should be able to buy whatever products they desire. ...
        Comment 1: Chairman Pai: … Internet users, as opposed to big government, deserve to buy the products we prefer. …
        Comment 2: Dear Commissioners:  … Americans, rather than big government, should be free to select whichever services they desire. …
        # <|assistant|>
        The duplication template used appears to be:
        [Greeting phrases][Suggest rejecting the previous administration's action][Emphasize that it is individuals rather than the government who should be free to purchase whatever products they want][Label the previous administration's action as a corruption of net neutrality].
        # Example 2
        # <|user|> Here are the comments:
        Comment 0: The FCC should throw out Chairman Ajit Pai's proposal to hand the government-subsidized ISP monopolies like AT&T, Comcast, and Verizon the legal cover to create Internet fast lanes, stripping consumers of the necessary access and privacy safeguards we demanded and so 
        Comment 1: The FCC should throw out Chairman Ajit Pai's proposal to give the government-subsidized telecom giants like AT&T, Comcast, and Verizon the authority to create Internet fast lanes, stripping Internet users of the necessary access and privacy rules we worked for and just recently won. 
        Comment 2: The FCC should reject Chairman Ajit Pai's proposal to hand the government-subsidized ISP monopolies like AT&T, Verizon, and Comcast the legal cover to throttle whatever they please, stripping Internet users of the meaningful access and privacy protections we demanded and so recently won. 
        # <|assistant|>
        The duplication template used appears to be:
        [Argue that the FCC should reject Chairman Ajit Pai's proposal to grant telecom giants authority to create fast lanes] [Highlight that this strips Internet users of access and privacy protections recently won].
        # <|user|> Here are the comments: {}
        # <|assistant|>
        """

    few_shot_prompt_genuine = """
        # <|system|> 
        You will receive a public comment on net neutrality. Your task is to summarize this comment.
        Your summarization should be Coherent, Consistent, and Relevant. Please make sure you read and understand the definitions carefully. 
        Coherence - collective quality of all sentences. The summary should be well-structured and well-organized. The summary should not just be a heap of related information but should be built from a sentence to a coherent body of information about a topic.
        Consistency - factual alignment between the summary and the comments. A factually consistent summary contains only statements that can be inferred from the comments.
        Relevance - selection of important opinions from the comments. The summary should include only important information from the comments. Moreover, the summarized template should include all key elements in the comments.
        # Example 1
        # <|user|> Here is the comment:  Access to the Internet has been deemed a basic human right already by many world authorities. To hand over its access and availability to private corporations, many of whom do NOT have the best interest of Americans or citizens of the world in mind, would be a wholly and grossly irresponsible action that would severely hamper the quality of life all across America. Please do not destroy the open Internet.
        # <|assistant|> The commenter support net neutrality because it ensures equal access to the Internet, which is a basic human right. Handing its access over to private corporations could hamper the quality of life all across America. 
        # Example 2
        # <|user|> Here is the comment: I am a Canadian studying abroad in the U.K. for my master's in engineering. 50% of my family lives in the United States, and protecting net neutrality is of utmost importance to maintaining a free, equal, democratic nation. Giving power to massive companies like Comcast, Verizon, T-Mobile, and the rich scumbags who want to take over net neutrality would be catastrophic to such a great country like the U.S.. Title II is key to maintaining the net neutrality and freedom we have now. Fight against these massive companies, keep Title II, and protect our net neutrality. Thank you.
        # <|assistant|> The commenter support net neutrality and expresses concern that giving power to the massive companies would be catastrophic to the U.S.
        # <|user|> Here is the comment: {}
        # <|assistant|>
        """

    responses = []
    for idx, dd in enumerate(document_clusters):
        if idx != len(document_clusters) - 1:
            source = ""
            for i, comm in enumerate(dd):
                source += f"Comment {i}: "
                source += comm
                source += "\n\n\n\n\n"
            output = ollama.generate(
                model=llm,
                prompt=few_shot_prompt_spam.format(source)
            )

            with open(f'clusters_output_{llm}.txt', "a", encoding="utf-8") as f:
                f.write(f"Cluster {idx}" + "*"*30 + "\n")
                f.write("Samples ------------------------\n")
                f.write(source + "\n")
                f.write("Summary ------------------------\n")
                f.write(str(output['response']) + "\n\n\n\n")

        else:
            samples = random.sample(dd, 5)
            for i, comm in enumerate(samples):
                output = ollama.generate(
                    model=llm,
                    prompt=few_shot_prompt_genuine.format(comm)
                )

                with open(f'clusters_output_{llm}.txt', "a", encoding="utf-8") as f:
                    f.write(f"Comment {i}:\n {comm} \n")
                    f.write(f"Summary of comment {i}: \n{output['response']} \n\n\n\n")
