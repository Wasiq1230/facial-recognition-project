from sklearn.datasets import fetch_lfw_people

# Downloads LFW into data/lfw_home/ (only the first time)
fetch_lfw_people(data_home="data", min_faces_per_person=0)
print("Done")
