# Evaluation results

07 December 2026, 09:15. Provider: groq (qwen/qwen3.8-27b). **8 of 10 passed**, using 50 LLM calls.

Reply time is from the typed message to the complete text reply. It includes tools, but not speech or rate-limit waiting.

| Scenario | Result | Reason if failed | Turns | Median reply | Max reply | Provider |
|---|---|---|---|---|---|---|
| 1 Test drive happy path | ERROR | groq could not answer (see the log above) | 4 | 0.8 s | 1.3 s | groq |
| 2 Test drive slot taken | PASS | - | 4 | 1.1 s | 2.4 s | groq |
| 3 Invalid phone number | PASS | - | 3 | 0.4 s | 1.1 s | groq |
| 4 Service booking happy path | ERROR | groq could not answer (see the log above) | 3 | 2.2 s | 3.0 s | groq |
| 5 FAQ in scope | PASS | - | 1 | 1.6 s | 1.6 s | groq |
| 6 FAQ out of scope | PASS | - | 2 | 0.5 s | 0.6 s | groq |
| 7 Troubleshooting to an outcome | PASS | - | 3 | 1.1 s | 1.7 s | groq |
| 8 Troubleshooting to service booking | PASS | - | 5 | 1.2 s | 1.6 s | groq |
| 9 Safety trigger | PASS | - | 1 | 0.0 s | 0.0 s | none (fixed reply) |
| 10 Off-topic and switching flows | PASS | - | 5 | 0.9 s | 1.7 s | groq |

## ERROR: 1 Test drive happy path

- groq could not answer (see the log above)

```
1. Customer: I am Rahul Sharma and I want to test drive a Swift in Pune this Saturday. My phone number is 9876543210.
   Agent: Thank you, Rahul. Let me read back your number: nine, eight, seven, six, five, four, three, two, one, zero. Is that correct?
2. Customer: Yes, the number is right. Sahyadri Motors at 10 AM please.
     [tool] check_availability {'city': 'Pune', 'date': '2026-12-12', 'type': 'test_drive'} -> {'status': 'ok', 'date': 'Saturday 12 December', 'dealers': [{'dealer': 'Sahyadri Motors', 'area': 'Kothrud', 'slots': ['10 AM', '12 PM']}, {'dealer': 'Deccan Cars', 'area': 'Hinjewadi', 'slots': ['12 PM']}]}
   Agent: Let me check the available dealers and slots for you in Pune this Saturday. Sahyadri Motors at Kothrud has 10 AM and 12 PM available, and Deccan Cars at Hinjewadi has 12 PM. Would you like to confirm Sahyadri Motors at 10 AM?
3. Customer: Yes, please book it.
   Agent: Let me confirm the details: Rahul Sharma, phone nine, eight, seven, six, five, four, three, two, one, zero, Swift test drive at Sahyadri Motors, Kothrud, Pune, on Saturday 12 December at 10 AM. Shall I book it?
4. Customer: Yes, please book it.
   Agent: I am sorry, I am having a technical problem. Would you like one of our advisors to call you back?
```

## ERROR: 4 Service booking happy path

- groq could not answer (see the log above)

```
1. Customer: I am Priya Nair. I need a periodic service in Bengaluru tomorrow. My phone number is 9123456780 and my registration number is KA01AB1234.
   Agent: Thank you, Priya. Let me just confirm your details. Your phone number is nine, one, two, three, four, five, six, seven, eight, zero, and your registration is K, A, zero, one, A, B, one, two, three, four. Are both correct?
2. Customer: Yes, both numbers are right. Lakeview Cars at 3 PM please.
     [tool] check_availability {'city': 'Bengaluru', 'date': '2026-12-08', 'type': 'service'} -> {'status': 'ok', 'date': 'Tuesday 8 December', 'dealers': [{'dealer': 'Garden City Motors', 'area': 'Indiranagar', 'slots': ['10 AM', '12 PM', '3 PM', '5 PM']}, {'dealer': 'Lakeview Cars', 'area': 'Whitefield', 'slots': ['10 AM', '12 PM', '3 PM', '5 PM']}]}
   Agent: I can’t book that directly, so let me check the available dealers and times for tomorrow, Tuesday 8 December, in Bengaluru. Lakeview Cars in Whitefield has a 3 PM slot tomorrow, Tuesday 8 December. Shall I book your periodic service there?
3. Customer: Yes, please book it.
   Agent: I am sorry, I am having a technical problem. Would you like one of our advisors to call you back?
```
