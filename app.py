from flask import Flask, request, jsonify
from flask_cors import CORS
import re
import os
import time

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

app = Flask(__name__)
CORS(app)

import os
api_key = os.getenv("GROQ_API_KEY")

# --- Globals ---
chain = None
vector_store = None
current_video_id = None
transcript_text = ""
chunk_count = 0
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def extract_video_id(url):
    pattern = r'(?:v=|\/)([0-9A-Za-z_-]{11}).*'
    match = re.search(pattern, url)
    return match.group(1) if match else None

def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


@app.route("/load", methods=["POST"])
def load_video():
    global chain, vector_store, current_video_id, transcript_text, chunk_count

    data = request.json
    youtube_url = data.get("url", "")

    if not youtube_url:
        return jsonify({"error": "No URL provided"}), 400

    vid = extract_video_id(youtube_url)
    if not vid:
        return jsonify({"error": "Invalid YouTube URL"}), 400

    try:
        # Step 1: Fetch transcript
        start_time = time.time()
        api = YouTubeTranscriptApi()
        transcript_list = api.list(vid)
        transcript_obj = transcript_list.find_transcript(['en'])
        raw_data = transcript_obj.fetch()

        transcript_parts = []
        for chunk in raw_data:
            if isinstance(chunk, dict):
                transcript_parts.append(chunk.get('text', ''))
            else:
                transcript_parts.append(getattr(chunk, 'text', ''))
        transcript_text = " ".join(transcript_parts)
        transcript_time = time.time() - start_time

        if not transcript_text.strip():
            return jsonify({"error": "Transcript is empty or unavailable"}), 400

        # Step 2: Chunk and embed
        start_time = time.time()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([transcript_text])
        chunk_count = len(chunks)
        
        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        embedding_time = time.time() - start_time

        # Step 3: Build chain
        start_time = time.time()
        llm = ChatGroq(temperature=0.2, model_name="llama-3.3-70b-versatile")
        prompt = PromptTemplate(
            template="""Answer the question based only on the context provided. Be concise and specific.

Context: {context}

Question: {question}

Answer:""",
            input_variables=['context', 'question']
        )

        chain = (
            RunnableParallel({
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough()
            })
            | prompt
            | llm
            | StrOutputParser()
        )

        # Generate summary
        summary = chain.invoke("Provide a concise summary highlighting the main points and key takeaways from this video.")
        chain_time = time.time() - start_time

        current_video_id = vid

        return jsonify({
            "summary": summary,
            "video_id": vid,
            "stats": {
                "transcript_length": len(transcript_text),
                "chunk_count": chunk_count,
                "transcript_time": round(transcript_time, 2),
                "embedding_time": round(embedding_time, 2),
                "summary_time": round(chain_time, 2)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask():
    global chain
    if chain is None:
        return jsonify({"error": "No video loaded. Load a video first."}), 400

    data = request.json
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        start_time = time.time()
        
        # Get relevant context chunks
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        relevant_docs = retriever.invoke(question)
        
        # Generate answer
        answer = chain.invoke(question)
        response_time = time.time() - start_time
        
        return jsonify({
            "answer": answer,
            "response_time": round(response_time, 2),
            "chunks_used": len(relevant_docs)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def get_stats():
    if current_video_id is None:
        return jsonify({"error": "No video loaded"}), 400
    
    return jsonify({
        "video_id": current_video_id,
        "transcript_length": len(transcript_text),
        "chunk_count": chunk_count,
        "model": "llama-3.3-70b-versatile",
        "embedding_model": "all-MiniLM-L6-v2"
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)





Here is the complete, corrected code for your entire Employee Management System project, incorporating the new main.py menu structure from the image you provided.
I have fleshed out the missing service functions (trainee_services and educator_services) so that all the options in your main.py menu will actually work when you run it.
### **1. The Models (models/ directory)**
**models/employee.py**
```python
class Employee:
    def __init__(self, employee_id, employee_name, email, mobile_num, job_location, job_level, job_designation):
        self.employee_id = employee_id
        self.employee_name = employee_name
        self.email = email
        self.mobile_num = mobile_num
        self.job_location = job_location
        self.job_level = job_level
        self.job_designation = job_designation

```
**models/educator.py**
```python
from models.employee import Employee

class Educator(Employee):
    def __init__(self, employee_id, employee_name, email, mobile_num, job_location, job_level, job_designation, skill_set, experience):
        super().__init__(
            employee_id,
            employee_name,
            email,
            mobile_num,
            job_location,
            job_level,
            job_designation
        )
        self.skill_set = skill_set
        self.experience = experience
        self.assigned_batches = {}
        self.session_handling_dates = {}

```
**models/trainee.py**
```python
from models.employee import Employee

class Trainee(Employee):
    def __init__(self, employee_id, employee_name, email, mobile_num, job_location, job_level, job_designation, batch_admin_name, sub_batch_admin_name):
        super().__init__(
            employee_id,
            employee_name,
            email,
            mobile_num,
            job_location,
            job_level,
            job_designation
        )
        self.batch = None
        self.batch_admin_name = batch_admin_name
        self.sub_batch_admin_name = sub_batch_admin_name
        self.assessment_scores = {}
        self.session_details = []

```
**models/batch.py**
```python
class Batch:
    def __init__(self, batch_id, batch_name, technology, track_name, start_date, end_date):
        self.batch_id = batch_id
        self.batch_name = batch_name
        self.technology = technology
        self.track_name = track_name
        self.start_date = start_date
        self.end_date = end_date
        self.trainees = []
        self.assessments = []
        self.educators = []

```
**models/assessment.py**
```python
class Assessment:
    def __init__(self, assessment_id, assessment_name, assessment_type, assessment_date, max_marks, pass_marks):
        self.assessment_id = assessment_id
        self.assessment_name = assessment_name
        self.assessment_type = assessment_type
        self.assessment_date = assessment_date
        self.max_marks = max_marks
        self.pass_marks = pass_marks
        self.scores = {}

```
### **2. The Services (services/ directory)**
**services/batch_services.py**
```python
from datetime import datetime
from models.batch import Batch

batches = []

def create_batch():
    try:
        batch_count = int(input("How many batches do you want to create? "))
        for count in range(batch_count):
            print(f"\nEnter the details of the batch {count+1}")
            batch_id = int(input("Enter the batch id: "))
            batch_name = input("Enter the batch name: ")
            technology = input("Enter the technology: ")
            track_name = input("Enter track name: ")
            
            start_date_str = input("Enter start date (YYYY-MM-DD): ")
            start_date = datetime.strptime(start_date_str, "%Y-%m-%d").date()
            
            end_date_str = input("Enter end date (YYYY-MM-DD): ")
            end_date = datetime.strptime(end_date_str, "%Y-%m-%d").date()

            batch = Batch(batch_id, batch_name, technology, track_name, start_date, end_date)
            batches.append(batch)

        print("Batches created successfully")
    except ValueError:
        print("Invalid input! Please ensure correct data formats.")

def view_batch():
    if len(batches) == 0:
        print("No batches available.")
    else:
        print("\n--- Batch List ---")
        for batch in batches:
            print(f"ID: {batch.batch_id} | Name: {batch.batch_name} | Tech: {batch.technology}")
            print(f"  Enrolled Trainees: {len(batch.trainees)}")
            print(f"  Assigned Educators: {len(batch.educators)}")

```
**services/trainee_services.py**
```python
from models.trainee import Trainee
from services.batch_services import batches

trainees = []

def add_trainee():
    try:
        emp_id = int(input("Enter Trainee Employee ID: "))
        name = input("Enter Name: ")
        email = input("Enter Email: ")
        mobile = input("Enter Mobile Number: ")
        location = input("Enter Job Location: ")
        level = input("Enter Job Level: ")
        designation = input("Enter Job Designation: ")
        admin = input("Enter Batch Admin Name: ")
        sub_admin = input("Enter Sub Batch Admin Name: ")

        trainee = Trainee(emp_id, name, email, mobile, location, level, designation, admin, sub_admin)
        trainees.append(trainee)
        print("Trainee added successfully!")
    except ValueError:
        print("Invalid input format.")

def view_trainee():
    if not trainees:
        print("No trainees available.")
    else:
        print("\n--- Trainee List ---")
        for t in trainees:
            batch_info = t.batch.batch_name if t.batch else "Not Enrolled"
            print(f"ID: {t.employee_id} | Name: {t.employee_name} | Batch: {batch_info}")

def enroll_trainee_to_batch():
    if not trainees or not batches:
        print("Please ensure both trainees and batches exist before enrolling.")
        return
        
    try:
        t_id = int(input("Enter Trainee ID to enroll: "))
        b_id = int(input("Enter Batch ID to enroll into: "))
        
        selected_trainee = next((t for t in trainees if t.employee_id == t_id), None)
        selected_batch = next((b for b in batches if b.batch_id == b_id), None)
        
        if selected_trainee and selected_batch:
            selected_batch.trainees.append(selected_trainee)
            selected_trainee.batch = selected_batch
            print(f"Trainee {selected_trainee.employee_name} successfully enrolled in {selected_batch.batch_name}!")
        else:
            print("Invalid Trainee ID or Batch ID.")
    except ValueError:
        print("Invalid input format. Please enter numeric IDs.")

```
**services/educator_services.py**
```python
from models.educator import Educator
from services.batch_services import batches

educators = []

def add_educator():
    try:
        emp_id = int(input("Enter Educator Employee ID: "))
        name = input("Enter Name: ")
        email = input("Enter Email: ")
        mobile = input("Enter Mobile Number: ")
        location = input("Enter Job Location: ")
        level = input("Enter Job Level: ")
        designation = input("Enter Job Designation: ")
        skills = input("Enter Skill Set (comma separated): ")
        exp = float(input("Enter Years of Experience: "))

        educator = Educator(emp_id, name, email, mobile, location, level, designation, skills, exp)
        educators.append(educator)
        print("Educator added successfully!")
    except ValueError:
        print("Invalid input format.")

def view_educator():
    if not educators:
        print("No educators available.")
    else:
        print("\n--- Educator List ---")
        for e in educators:
            print(f"ID: {e.employee_id} | Name: {e.employee_name} | Skills: {e.skill_set}")

def add_educator_to_batch():
    if not educators or not batches:
        print("Please ensure both educators and batches exist before assigning.")
        return
        
    try:
        e_id = int(input("Enter Educator ID to assign: "))
        b_id = int(input("Enter Batch ID to assign them to: "))
        
        selected_educator = next((e for e in educators if e.employee_id == e_id), None)
        selected_batch = next((b for b in batches if b.batch_id == b_id), None)
        
        if selected_educator and selected_batch:
            selected_batch.educators.append(selected_educator)
            selected_educator.assigned_batches[selected_batch.batch_id] = selected_batch.batch_name
            print(f"Educator {selected_educator.employee_name} successfully assigned to {selected_batch.batch_name}!")
        else:
            print("Invalid Educator ID or Batch ID.")
    except ValueError:
        print("Invalid input format. Please enter numeric IDs.")

```
### **3. The Main Execution File**
**main.py** (Based exactly on the structure in your screenshot)
```python
from services.batch_services import create_batch, view_batch
from services.trainee_services import add_trainee, view_trainee, enroll_trainee_to_batch
from services.educator_services import add_educator, view_educator, add_educator_to_batch

print("Employee management system")

while True:
    print("\n 1. create a batch")
    print("\n 2. add trainee")
    print("\n 3. enroll trainee to batch")
    print("\n 4. add educator to batch")
    print("\n 5. view batch")
    print("\n 6. view trainee")
    print("\n 7. view educator")
    print("\n 8. exit")

    try:
        choice = int(input("\n Enter your choice: "))
        
        if choice == 1:
            create_batch()
        elif choice == 2:
            add_trainee()
        elif choice == 3:
            enroll_trainee_to_batch()
        elif choice == 4:
            add_educator_to_batch()
        elif choice == 5:
            view_batch()
        elif choice == 6:
            view_trainee()
        elif choice == 7:
            view_educator()
        elif choice == 8:
            print("Exiting system. Goodbye!")
            break
        else:
            print("Invalid choice. Please choose a number between 1 and 8.")
            
    except ValueError:
        print("Invalid input! Please enter a number.")

```





