#!/usr/bin/env python3
"""
Kali AI CLI
Command-line interface for interacting with the AI model.
"""

import json
import os
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

class KaliAI_CLI:
    def __init__(self, model_dir="./trained_model", data_file="./ai_model_data/dataset.json"):
        self.model_dir = model_dir
        self.data_file = data_file
        self.tokenizer = None
        self.model = None
        self.dataset = []
        self.new_interactions = []

    def load_model(self):
        """Load the trained model and tokenizer."""
        print("Loading model...")
        try:
            self.tokenizer = GPT2Tokenizer.from_pretrained(self.model_dir)
            self.model = GPT2LMHeadModel.from_pretrained(self.model_dir)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Please make sure you have trained the model by running train_fixed.py")
            exit()

    def load_dataset(self):
        """Load the dataset from the JSON file."""
        try:
            with open(self.data_file, 'r') as f:
                self.dataset = json.load(f)
        except FileNotFoundError:
            print("Dataset file not found. Starting with an empty dataset.")
        except json.JSONDecodeError:
            print("Error decoding JSON from the dataset file. Starting with an empty dataset.")

    def save_new_interactions(self):
        """Save new interactions to the dataset file."""
        if not self.new_interactions:
            return

        self.dataset.extend(self.new_interactions)
        try:
            with open(self.data_file, 'w') as f:
                json.dump(self.dataset, f, indent=2)
            self.new_interactions = []  # Clear the list after saving
        except Exception as e:
            print(f"Error saving new interactions: {e}")

    def search_exact_match(self, prompt):
        """Search for an exact match in the dataset."""
        for item in self.dataset:
            if item.get('prompt', '').lower() == prompt.lower():
                return item.get('response')
        return None

    def generate_response(self, prompt):
        """Generate a response using the AI model."""
        try:
            formatted_prompt = f"Prompt: {prompt}\nResponse:"
            encoding = self.tokenizer.encode_plus(formatted_prompt, return_tensors='pt')
            input_ids = encoding["input_ids"]
            attention_mask = encoding["attention_mask"]

            with torch.no_grad():
                output = self.model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_length=100,
                    num_return_sequences=1,
                    no_repeat_ngram_size=2,
                    pad_token_id=self.tokenizer.eos_token_id
                )
                
                predicted_text = self.tokenizer.decode(output[0], skip_special_tokens=True)
                response = predicted_text.split('Response:')[1].strip()
                return response
        except Exception as e:
            print(f"Error generating response: {e}")
            return "I am sorry, I am having trouble generating a response right now."

    def start(self):
        """Start the CLI interaction."""
        self.load_model()
        self.load_dataset()

        print("\nWelcome to the Kali AI CLI!")
        print("Type your prompts below. Type '/exit' to quit or '/train' to save interactions and exit.")

        while True:
            try:
                user_prompt = input("> ")

                if user_prompt.lower() == '/exit':
                    print("Exiting without saving new interactions. Goodbye!")
                    break
                
                if user_prompt.lower() == '/train':
                    self.save_new_interactions()
                    print("New interactions saved. Please run train_fixed.py to retrain the model. Goodbye!")
                    break

                # 1. Search for exact match
                exact_response = self.search_exact_match(user_prompt)
                if exact_response:
                    print(f"AI: {exact_response}")
                    continue

                # 2. Generate response with AI model
                ai_response = self.generate_response(user_prompt)
                print(f"AI: {ai_response}")

                # 3. Add new interaction to the list
                self.new_interactions.append({"prompt": user_prompt, "response": ai_response})

            except KeyboardInterrupt:
                print("\nExiting... Goodbye!")
                break
            except Exception as e:
                print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    cli = KaliAI_CLI()
    cli.start()
