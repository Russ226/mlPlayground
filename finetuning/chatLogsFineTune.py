import pandas as pd
# [message_id, parent_id, user_id, created_date, text, role, lang, review_count, review_result, deleted, rank, synthetic, model_name, detoxify, message_tree_id, tree_state, emojis, labels]
EOT = "<|endoftext|>"
CHAT_LOG_BASE_PATH = "D:/LLMTraining/oasst1/data"
TRAINING_FILENAME = "/train-00000-of-00001-b42a775f407cee45.parquet"
VAL_FILENAME = "/validation-00000-of-00001-134b8fd0c89408b6.parquet"

class Message:
    def __init__(self, message_id, parent_id, text, role, message_tree_id):
        self.message_id = message_id
        self.parent_id = parent_id
        self.text = text
        self.role = role
        self.message_tree_id = message_tree_id
        self.replies = []
    def __repr__(self):
        return f"message_id: {self.message_id}\n parent_id: {self.parent_id}\n text: {self.text}\n message_tree_id: {self.message_tree_id}\n replies:\n [\n {self.replies} \n]"
    
    def add_reply(self, m):
        if m is None:
            return
        
        if any(reply.message_id == m.message_id for reply in self.replies): 
            return
        
        self.replies.append(m)
        
    def get_replies(self):
        return self.replies    
    
df = pd.read_parquet(f"{CHAT_LOG_BASE_PATH}/{TRAINING_FILENAME}")

## pre filter
df =  df.loc[
    (df["tree_state"] == "ready_for_export") &
    (df["deleted"] == False) &
    (df["lang"] == "en")
]


root_messages = df.loc[df['parent_id'].isna()]
parsed_root_messages = []

for _, rm in root_messages.iterrows():
    new_m = Message(rm['message_id'], None, rm['text'], rm['role'], rm['message_tree_id'])
    parsed_root_messages.append(new_m)
    
def create_replies(df, message):
    query_rs = df.loc[df['parent_id'] == message.message_id]
    
    for _, r in query_rs.iterrows():
        new_m = Message(r['message_id'], message.message_id, r['text'], r['role'], r['message_tree_id'])
        create_replies(df, new_m)
        message.add_reply(new_m)
    
print(parsed_root_messages)