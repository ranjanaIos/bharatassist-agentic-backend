from agent import BharatAgent
from voice import record_audio, speech_to_text, text_to_speech

if __name__ == "__main__":

    agent = BharatAgent()

    print("🎙️ BharatAssist Voice Agent Started")
    print("Press ENTER to speak or type 'exit' to quit\n")

    while True:

        cmd = input("> ")

        if cmd.lower() == "exit":
            break

        # Record voice
        audio_file = record_audio(duration=5)

        # Convert speech to text
        user_input = speech_to_text(audio_file)

        if not user_input:
            print("⚠️ No speech detected.")
            continue

        # Run agent
        response = agent.handle_query(user_input)

        if not response:
            response = "I need more information to help you."

        print("🤖 AI:", response)

        if response.strip():
            text_to_speech(response)