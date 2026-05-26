import tkinter as tk
from tkinter import filedialog
from tkinter import *
from PIL import ImageTk, Image
import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logging
import tensorflow as tf
import speech_recognition as sr  # For voice assistant
from threading import Thread  # To handle voice assistant in a separate thread
from textblob import TextBlob  # For text processing and transformations
import googletrans  # For translation
from gtts import gTTS  # For text-to-speech
import pygame  # For audio playback
import time  # For generating unique filenames
import random  # For adding humor or randomness

# Initialize pygame mixer for audio playback
pygame.mixer.init()

# Load the trained model and utilities
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from pickle import load
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Load InceptionV3 with pre-trained weights
base_model = InceptionV3(weights='imagenet')
vgg_model = Model(base_model.input, base_model.layers[-2].output)

# Function to preprocess the image
def preprocess_img(img_path):
    img = load_img(img_path, target_size=(299, 299))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)  # Add one more dimension
    x = preprocess_input(x)
    return x

# Function to encode the image into a feature vector
def encode(image):
    image = preprocess_img(image)
    vec = vgg_model.predict(image, verbose=0)  # Suppress prediction messages
    vec = np.reshape(vec, (vec.shape[1]))
    return vec

# Load word-to-index and index-to-word mappings
# Load word-to-index and index-to-word mappings
pickle_in = open("wordtoix.pkl", "rb")
wordtoix = load(pickle_in)

pickle_in = open("ixtoword.pkl", "rb")
ixtoword = load(pickle_in)

max_length = 74

# Greedy search for caption generation
def greedy_search(pic):
    start = 'startseq'
    for i in range(max_length):
        seq = [wordtoix[word] for word in start.split() if word in wordtoix]
        seq = pad_sequences([seq], maxlen=max_length)
        yhat = model.predict([pic, seq], verbose=0)  # Suppress prediction messages
        yhat = np.argmax(yhat)
        word = ixtoword.get(yhat, 'UNK')  # Use 'UNK' for unknown indices
        start += ' ' + word
        if word == 'endseq':
            break
    final = start.split()
    final = final[1:-1]
    final = ' '.join(final)
    return final

# Beam search for caption generation
def beam_search(image, beam_index=3):
    start = [wordtoix["startseq"]]
    start_word = [[start, 0.0]]
    
    while len(start_word[0][0]) < max_length:
        temp = []
        for s in start_word:
            par_caps = pad_sequences([s[0]], maxlen=max_length)
            e = image
            preds = model.predict([e, np.array(par_caps)], verbose=0)  # Suppress prediction messages
            word_preds = np.argsort(preds[0])[-beam_index:]
            for w in word_preds:
                next_cap, prob = s[0][:], s[1]
                next_cap.append(w)
                prob += preds[0][w]
                temp.append([next_cap, prob])
        start_word = temp
        start_word = sorted(start_word, reverse=False, key=lambda l: l[1])
        start_word = start_word[-beam_index:]
    
    start_word = start_word[-1][0]
    intermediate_caption = [ixtoword[i] for i in start_word]
    final_caption = []
    for i in intermediate_caption:
        if i != 'endseq':
            final_caption.append(i)
        else:
            break
    final_caption = ' '.join(final_caption[1:])
    return final_caption

# Load the pre-trained model
model = load_model('new-model-1.h5')
print("Model loaded successfully!")

# Initialize GUI
top = tk.Tk()
top.geometry('800x600')
top.title('Caption Generator')
top.configure(background='#CDCDCD')

# Heading
heading = Label(top, text="Caption Generator (Flickr30k)", pady=20, font=('arial', 22, 'bold'))
heading.configure(background='#CDCDCD', foreground='#FF6347')
heading.pack()

# Labels for captions
label = Label(top, background='#CDCDCD', font=('arial', 15))
label1 = Label(top, background='#CDCDCD', font=('arial', 15))
label2 = Label(top, background='#CDCDCD', font=('arial', 15))

# Place caption labels above the image
label.pack(side=TOP, pady=10)
label1.pack(side=TOP, pady=10)
label2.pack(side=TOP, pady=10)

# Image display
sign_image = Label(top)
sign_image.pack(side=TOP, pady=10)

# Function to classify the uploaded image
def classify(file_path):
    global label_packed
    enc = encode(file_path)
    image = enc.reshape(1, 2048)
    
    # Generate captions using Greedy Search
    pred = greedy_search(image)
    print("Greedy Search Caption:", pred)  # Debug: Print to console
    label.configure(foreground='#000', text='Greedy: ' + pred)
    top.update_idletasks()  # Force GUI update
    
    # Generate captions using Beam Search (k=3)
    beam_3 = beam_search(image)
    print("Search (k=3) Caption:", beam_3)  # Debug: Print to console
    label1.configure(foreground='#011638', text='Beam_3: ' + beam_3)
    top.update_idletasks()  # Force GUI update
    
    # Generate captions using Beam Search (k=5)
    beam_5 = beam_search(image, 5)
    print("Search (k=5) Caption:", beam_5)  # Debug: Print to console
    label2.configure(foreground='#228B22', text='Beam_5: ' + beam_5)
    top.update_idletasks()  # Force GUI update
    
    # Enable Voice Assistant Button after caption generation
    voice_button.config(state=NORMAL)
    # Clear the main heading and other captions
    heading.configure(text="Voice Assistant Enabled")
    label.configure(text='')
    label2.configure(text='')

# Function to show the "Generate" button
def show_classify_button(file_path):
    classify_b = Button(top, text="Generate", command=lambda: classify(file_path), padx=10, pady=5)
    classify_b.configure(background='#364156', foreground='white', font=('arial', 10, 'bold'))
    classify_b.pack(side=BOTTOM, pady=10)

# Function to upload an image
def upload_image():
    try:
        file_path = filedialog.askopenfilename()
        uploaded = Image.open(file_path)
        uploaded.thumbnail(((top.winfo_width() / 2.25), (top.winfo_height() / 2.25)))
        im = ImageTk.PhotoImage(uploaded)
        sign_image.configure(image=im)
        sign_image.image = im
        label.configure(text='')
        label1.configure(text='')
        label2.configure(text='')
        show_classify_button(file_path)
    except:
        pass

# Function to handle voice commands
def voice_assistant():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        audio = recognizer.listen(source)
        try:
            command = recognizer.recognize_google(audio).lower()
            print("You said:", command)
            process_voice_command(command)
        except sr.UnknownValueError:
            print("Sorry, I could not understand the audio.")
        except sr.RequestError:
            print("Could not request results; check your internet connection.")

# Function to process voice commands and modify captions
def process_voice_command(command):
    if "translate" in command:
        translate_caption(command)
    elif "emotional" in command:
        change_emotional_tone(command)
    elif "style" in command:
        change_descriptive_style(command)
    elif "perspective" in command:
        change_perspective(command)
    elif "functional" in command:
        change_functional_style(command)
    elif "humor" in command:
        add_humor(command)
    elif "rhyme" in command:
        make_it_rhyme(command)
    elif "philosophical" in command:
        make_it_philosophical(command)
    elif "story" in command:
        make_it_story(command)
    elif "mystery" in command:
        add_mystery(command)
    elif "inspirational" in command:
        make_it_inspirational(command)
    else:
        print("Command not recognized.")

# Function to translate the caption
def translate_caption(command):
    caption = label1.cget("text").split(": ")[1]
    try:
        lang = command.split("to")[1].strip()  # Extract language from command
    except IndexError:
        print("Please specify a language to translate into.")
        return
    translator = googletrans.Translator()
    try:
        translated = translator.translate(caption, dest=lang)
        new_caption = translated.text
        label1.configure(text='Beam_3: ' + new_caption)
        speak_caption(new_caption)  # Speak the translated caption
    except Exception as e:
        print("Translation failed:", e)

# Function to change emotional tone
def change_emotional_tone(command):
    caption = label1.cget("text").split(": ")[1]
    tone = command.split("to")[1].strip()  # Extract tone from command
    if tone == "funny":
        new_caption = f"{caption} LOL! 😂"
    elif tone == "sad":
        new_caption = f"{caption} 😢 So melancholic..."
    elif tone == "romantic":
        new_caption = f"{caption} 💖 So lovely!"
    elif tone == "angry":
        new_caption = f"{caption} 😡 How frustrating!"
    elif tone == "motivational":
        new_caption = f"{caption} 💪 You can do it!"
    else:
        new_caption = caption  # Default to original caption if tone is not recognized
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to change descriptive style
def change_descriptive_style(command):
    caption = label1.cget("text").split(": ")[1]
    style = command.split("to")[1].strip()  # Extract style from command
    if style == "poetic":
        new_caption = f"Like a dream, {caption} 🌙"
    elif style == "scientific":
        new_caption = f"Analyzing the scene: {caption} 🔬"
    elif style == "historical":
        new_caption = f"In the annals of history, {caption} 📜"
    else:
        new_caption = caption  # Default to original caption if style is not recognized
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to change perspective
def change_perspective(command):
    caption = label1.cget("text").split(": ")[1]
    perspective = command.split("to")[1].strip()  # Extract perspective from command
    if perspective == "first person":
        new_caption = f"I see {caption} 👀"
    elif perspective == "second person":
        new_caption = f"You are looking at {caption} 👁️"
    elif perspective == "animal":
        new_caption = f"The animal sees {caption} 🐾"
    elif perspective == "third person":
        new_caption = f"They observe {caption} 👥"
    else:
        new_caption = caption  # Default to original caption if perspective is not recognized
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to change functional style
def change_functional_style(command):
    caption = label1.cget("text").split(": ")[1]
    style = command.split("to")[1].strip()  # Extract style from command
    if style == "clickbait":
        new_caption = f"You won't believe what's happening here! {caption} 🚨"
    elif style == "hashtag":
        new_caption = f"{caption} #Amazing #Nature #Photography"
    elif style == "emoji":
        new_caption = f"{caption} 🌟✨🔥"
    else:
        new_caption = caption  # Default to original caption if style is not recognized
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to add humor or puns
def add_humor(command):
    caption = label1.cget("text").split(": ")[1]
    jokes = [
        "Why did the chicken cross the road? To see this!",
        "This is so funny, I forgot to laugh!",
        "I told my computer I needed a break, and now it won't stop sending me Kit-Kats."
    ]
    new_caption = f"{caption} {random.choice(jokes)}"
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to make the caption rhyme
def make_it_rhyme(command):
    caption = label1.cget("text").split(": ")[1]
    rhymes = [
        f"{caption}, it's a sight to behold, like a story untold.",
        f"{caption}, shining so bright, like a star in the night."
    ]
    new_caption = random.choice(rhymes)
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to make the caption philosophical
def make_it_philosophical(command):
    caption = label1.cget("text").split(": ")[1]
    philosophical_quotes = [
        f"{caption}... What is reality but a reflection of our perceptions?",
        f"{caption}... In the grand scheme of the universe, what does it all mean?"
    ]
    new_caption = random.choice(philosophical_quotes)
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to make the caption a mini-story
def make_it_story(command):
    caption = label1.cget("text").split(": ")[1]
    stories = [
        f"Once upon a time, there was {caption}. It was a sight to behold.",
        f"In a land far away, {caption} became the talk of the town."
    ]
    new_caption = random.choice(stories)
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to add mystery to the caption
def add_mystery(command):
    caption = label1.cget("text").split(": ")[1]
    mysterious_lines = [
        f"{caption}... But what lies beyond?",
        f"{caption}... The truth is out there."
    ]
    new_caption = random.choice(mysterious_lines)
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to make the caption inspirational
def make_it_inspirational(command):
    caption = label1.cget("text").split(": ")[1]
    inspirational_quotes = [
        f"{caption}... A reminder that greatness is within us all.",
        f"{caption}... Proof that even the smallest things can inspire."
    ]
    new_caption = random.choice(inspirational_quotes)
    label1.configure(text='Beam_3: ' + new_caption)
    speak_caption(new_caption)  # Speak the modified caption

# Function to speak the caption
def speak_caption(caption):
    try:
        # Generate a unique filename for the audio
        filename = f"caption_{int(time.time())}.mp3"
        tts = gTTS(text=caption, lang='en')
        tts.save(filename)
        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():  # Wait for the audio to finish playing
            continue
    except Exception as e:
        print("Error playing audio:", e)

# Voice Assistant Button (initially disabled)
voice_button = Button(top, text="Voice Assistant", command=lambda: Thread(target=voice_assistant).start(), padx=10, pady=5)
voice_button.configure(background='#364156', foreground='white', font=('arial', 10, 'bold'), state=DISABLED)
voice_button.pack(side=BOTTOM, pady=10)

# Upload button
upload = Button(top, text="Upload an image", command=upload_image, padx=10, pady=5)
upload.configure(background='#364156', foreground='white', font=('arial', 10, 'bold'))
upload.pack(side=BOTTOM, pady=10)

# Run the GUI
top.mainloop()