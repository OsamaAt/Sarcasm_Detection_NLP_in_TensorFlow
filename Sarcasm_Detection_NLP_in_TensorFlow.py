# import tensorflow as tf 
# import tensorflow_datasets as tfds 
# import io 
# import json 
# import numpy as np 
# import matplotlib.pyplot as plt 

# with open(r'C:\X\Deep_Learning\Datasets for RNN\sarcasm.json' , 'r') as f :
#   datastore=json.load(f)

# sentences=[]
# labels=[]

# for item in datastore :
#   sentences.append(item['headline'])
#   labels.append(item['is_sarcastic'])

# TRAINING_SIZE=20000
# VOCAB_SIZE=10000
# MAX_LENGTH=120
# EMBEDDING_DIM=16

# train_sentences=sentences[0:TRAINING_SIZE]
# test_sentences=sentences[TRAINING_SIZE:]

# train_label=sentences[0:TRAINING_SIZE]
# test_label=sentences[TRAINING_SIZE:]

# vectorize_layer=tf.keras.layers.TextVectorization(max_tokens=VOCAB_SIZE , output_sequence_length=MAX_LENGTH)

# vectorize_layer.adapt(train_sentences)

# train_sequence=vectorize_layer(train_sentences)
# test_sequence=vectorize_layer(test_sentences)

# train_dataset=tf.data.Dataset.from_tensor_slices((train_sequence , train_label))
# test_dataset=tf.data.Dataset.from_tensor_slices((test_sequence , test_label))

# for example in train_dataset.take(2):
#   print(example)
#   print()


# SHUFFLE_BUFFER_SIZE = 1000
# PREFETCH_BUFFER_SIZE = tf.data.AUTOTUNE
# BATCH_SIZE = 32

# train_dataset_final = (train_dataset
#                        .cache()
#                        .shuffle(SHUFFLE_BUFFER_SIZE)
#                        .prefetch(PREFETCH_BUFFER_SIZE)
#                        .batch(BATCH_SIZE)
#                        )

# test_dataset_final = (test_dataset
#                       .cache()
#                       .prefetch(PREFETCH_BUFFER_SIZE)
#                       .batch(BATCH_SIZE)
#                       )

# gap1d=tf.keras.layers.GlobalAveragePooling1D()

# sample_array = np.array([[[10,2],[1,3],[1,1]]])

# print(f'The Sample Array : {sample_array}')
# print(f'The Shape Of Sample Array : {sample_array.shape}')

# output=gap1d(sample_array)

# print(f'output shape of gap1d_layer: {output.shape}')
# print(f'output array of gap1d_layer: {output.numpy()}')

# model=tf.keras.models.Sequential([
#   tf.keras.Input(shape=(MAX_LENGTH,)),
#   tf.keras.layers.Embedding(VOCAB_SIZE , EMBEDDING_DIM),
#   tf.keras.layers.GlobalAveragePooling1D(),
#   tf.keras.layers.Dense(24 , activation='relu'),
#   tf.keras.layers.Dense(1 , activation='sigmoid')
# ])
# model.summary()

# model.compile(optimizer='adam' , loss='binary_crossentropy' , metrics=['accuracy'])

# history = model.fit(train_dataset_final, epochs=30, validation_data=test_dataset_final, verbose=2)

# # Plot utility
# def plot_graphs(history, string):
#   plt.plot(history.history[string])
#   plt.plot(history.history['val_'+string])
#   plt.xlabel("Epochs")
#   plt.ylabel(string)
#   plt.legend([string, 'val_'+string])
#   plt.show()

# # Plot the accuracy and loss
# plot_graphs(history, "accuracy")
# plot_graphs(history, "loss")

# # Get the embedding layer from the model (i.e. first layer)
# embedding_layer = model.layers[0]

# # Get the weights of the embedding layer
# embedding_weights = embedding_layer.get_weights()[0]

# # Print the shape. Expected is (vocab_size, embedding_dim)
# print(embedding_weights.shape)

# # Open writeable files
# out_v = io.open('vecs.tsv', 'w', encoding='utf-8')
# out_m = io.open('meta.tsv', 'w', encoding='utf-8')

# # Get the word list
# vocabulary = vectorize_layer.get_vocabulary()

# # Initialize the loop. Start counting at `1` because `0` is just for the padding
# for word_num in range(1, len(vocabulary)):

#   # Get the word associated with the current index
#   word_name = vocabulary[word_num]

#   # Get the embedding weights associated with the current index
#   word_embedding = embedding_weights[word_num]

#   # Write the word name
#   out_m.write(word_name + "\n")

#   # Write the word embedding
#   out_v.write('\t'.join([str(x) for x in word_embedding]) + "\n")

# # Close the files
# out_v.close()
# out_m.close()

import json
import io
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Load the JSON file
with open(r'C:\X\Deep_Learning\Datasets for RNN\sarcasm.json','r') as f :
    datastore = json.load(f)

# Initialize the lists
sentences = []
labels = []

# Collect sentences and labels into the lists
for item in datastore:
    sentences.append(item['headline'])
    labels.append(item['is_sarcastic'])

# Number of examples to use for training
TRAINING_SIZE = 20000

# Vocabulary size of the tokenizer
VOCAB_SIZE = 10000

# Maximum length of the padded sequences
MAX_LENGTH = 32

# Output dimensions of the Embedding layer
EMBEDDING_DIM = 16

# Split the sentences
train_sentences = sentences[0:TRAINING_SIZE]
test_sentences = sentences[TRAINING_SIZE:]

# Split the labels
train_labels = labels[0:TRAINING_SIZE]
test_labels = labels[TRAINING_SIZE:]

# Instantiate the vectorization layer
vectorize_layer = tf.keras.layers.TextVectorization(max_tokens=VOCAB_SIZE, output_sequence_length=MAX_LENGTH)

# Generate the vocabulary based on the training inputs
vectorize_layer.adapt(train_sentences)

# Apply the vectorization layer on the train and test inputs
train_sequences = vectorize_layer(train_sentences)
test_sequences = vectorize_layer(test_sentences)

# Combine input-output pairs for training
train_dataset_vectorized = tf.data.Dataset.from_tensor_slices((train_sequences,train_labels))
test_dataset_vectorized = tf.data.Dataset.from_tensor_slices((test_sequences,test_labels))

# View 2 examples
for example in train_dataset_vectorized.take(2):
  print(example)
  print()

SHUFFLE_BUFFER_SIZE = 1000
PREFETCH_BUFFER_SIZE = tf.data.AUTOTUNE
BATCH_SIZE = 32

# Optimize the datasets for training
train_dataset_final = (train_dataset_vectorized
                       .cache()
                       .shuffle(SHUFFLE_BUFFER_SIZE)
                       .prefetch(PREFETCH_BUFFER_SIZE)
                       .batch(BATCH_SIZE)
                       )

test_dataset_final = (test_dataset_vectorized
                      .cache()
                      .prefetch(PREFETCH_BUFFER_SIZE)
                      .batch(BATCH_SIZE)
                      )

# Initialize a GlobalAveragePooling1D (GAP1D) layer
gap1d_layer = tf.keras.layers.GlobalAveragePooling1D()

# Define sample array
sample_array = np.array([[[10,2],[1,3],[1,1]]])

# Print shape and contents of sample array
print(f'shape of sample_array = {sample_array.shape}')
print(f'sample array: {sample_array}')

# Pass the sample array to the GAP1D layer
output = gap1d_layer(sample_array)

# Print shape and contents of the GAP1D output array
print(f'output shape of gap1d_layer: {output.shape}')
print(f'output array of gap1d_layer: {output.numpy()}')

# Build the model
model = tf.keras.Sequential([
    tf.keras.Input(shape=(MAX_LENGTH,)),
    tf.keras.layers.Embedding(VOCAB_SIZE, EMBEDDING_DIM),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(24, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Print the model summary
model.summary()

# Compile the model
model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'])

# Train the model
history = model.fit(train_dataset_final, epochs=30, validation_data=test_dataset_final, verbose=2)

# Plot utility
def plot_graphs(history, string):
  plt.plot(history.history[string])
  plt.plot(history.history['val_'+string])
  plt.xlabel("Epochs")
  plt.ylabel(string)
  plt.legend([string, 'val_'+string])
  plt.show()

# Plot the accuracy and loss
plot_graphs(history, "accuracy")
plot_graphs(history, "loss")

# Get the embedding layer from the model (i.e. first layer)
embedding_layer = model.layers[0]

# Get the weights of the embedding layer
embedding_weights = embedding_layer.get_weights()[0]

# Print the shape. Expected is (vocab_size, embedding_dim)
print(embedding_weights.shape)

# Open writeable files
out_v = io.open('vecs.tsv', 'w', encoding='utf-8')
out_m = io.open('meta.tsv', 'w', encoding='utf-8')

# Get the word list
vocabulary = vectorize_layer.get_vocabulary()

# Initialize the loop. Start counting at `1` because `0` is just for the padding
for word_num in range(1, len(vocabulary)):

  # Get the word associated with the current index
  word_name = vocabulary[word_num]

  # Get the embedding weights associated with the current index
  word_embedding = embedding_weights[word_num]

  # Write the word name
  out_m.write(word_name + "\n")

  # Write the word embedding
  out_v.write('\t'.join([str(x) for x in word_embedding]) + "\n")

# Close the files
out_v.close()
out_m.close()