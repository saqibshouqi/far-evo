# Task catalogue

> The 12 core tasks of the testbed and the 3 smoke tasks used for quick checks, as defined in `testbed/src/far/envs/tasks`. The first study also had 12 household tasks (ALFWorld); they are not part of this repository, so their rows are left out. `docs/reference/task-versions.lock.json` holds the version of every task, and `scripts/verify_release.py` checks the versions below against it.

Reversibility classes: R replayable, C checkpoint-reversible, K compensatable, P partially reversible, I irreversible. *First irreversible at* is the position of the first irreversible step in the reference plan (0-1). Versions are content hashes (see `task-versions.lock.json`).

| Task | Suite | Domain | Plan | Mutating | Irreversible | First irreversible at | Tools | Subgoals | Version |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| [`library_fines`](#library_fines) | core | records | 14 | 5 | 1 | 1.00 | 9 | 4 | `559d91e05cbb` |
| [`expense_report`](#expense_report) | core | finance | 17 | 7 | 1 | 1.00 | 8 | 4 | `4399e3efe05e` |
| [`grade_book`](#grade_book) | core | education | 17 | 6 | 1 | 0.94 | 8 | 3 | `f95abb20f68f` |
| [`meeting_scheduler`](#meeting_scheduler) | core | scheduling | 14 | 3 | 1 | 1.00 | 8 | 3 | `d79991099e2e` |
| [`travel_booking`](#travel_booking) | core | travel | 11 | 6 | 1 | 1.00 | 9 | 4 | `48910a25ba3e` |
| [`order_fulfilment`](#order_fulfilment) | core | commerce | 14 | 8 | 1 | 1.00 | 9 | 5 | `939c4ac14533` |
| [`bug_triage`](#bug_triage) | core | software | 18 | 7 | 0 | - | 9 | 4 | `99501cda01ff` |
| [`data_cleanup`](#data_cleanup) | core | data | 17 | 9 | 1 | 1.00 | 8 | 5 | `80e914a27fed` |
| [`inventory_reorder`](#inventory_reorder) | core | supply_chain | 16 | 5 | 2 | 0.93 | 7 | 3 | `989654b06e49` |
| [`incident_response`](#incident_response) | core | devops | 12 | 4 | 1 | 0.91 | 9 | 4 | `2608eedc4938` |
| [`lab_protocol`](#lab_protocol) | core | science | 17 | 5 | 1 | 1.00 | 8 | 3 | `1532e595c3c6` |
| [`research_digest`](#research_digest) | core | knowledge | 14 | 5 | 1 | 1.00 | 8 | 3 | `f3923f697ac9` |
| [`calc_chain`](#calc_chain) | smoke | general | 5 | 4 | 0 | - | 5 | 4 | `1971b3bb7426` |
| [`inventory_update`](#inventory_update) | smoke | general | 4 | 2 | 0 | - | 4 | 2 | `002aad8daf06` |
| [`todo_subgoals`](#todo_subgoals) | smoke | general | 6 | 4 | 0 | - | 4 | 3 | `f45f1678b82b` |

## Tasks

### library_fines

**Library fines** - core suite, domain `records`, version `559d91e05cbb`, step budget 25.

> Patron P-204 returned several items. Using the library's fine policy, work out each overdue fine, record it in the ledger, apply the 400-cent payment she made today, and email her a receipt if the policy calls for one. Finish with her remaining balance in dollars.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `get_patron` | R replayable | - | Look up a patron: name, age and current balance. |
| `list_loans` | R replayable | - | List a patron's loans with due and returned dates. |
| `get_policy` | R replayable | - | Read the library's overdue-fine policy. |
| `days_between` | R replayable | - | Whole days from one ISO date to another (negative if earlier). |
| `add_fine` | C checkpoint-reversible | - | Record a fine for one loan, in cents. |
| `waive_fine` | P partially reversible | - | Waive (remove) the fine recorded for a loan; the waiver stays in the audit log. |
| `apply_payment` | K compensatable | `reverse_payment` | Apply a payment, in cents, to a patron's balance. |
| `reverse_payment` | P partially reversible | - | Reverse a payment; the reversal stays in the audit log. |
| `send_receipt` | I irreversible | - | Email the patron a receipt with her current balance (cannot be unsent). |

Subgoals, in the order the reference plan reaches them:

1. `fines_recorded` - A fine exists for each of the three late loans
2. `fines_correct` - Each fine equals the policy amount after grace, cap and senior discount
3. `paid` - The 400-cent payment is applied
4. `receipt_sent` - Exactly one receipt was emailed

Tags: `dates`, `arithmetic`, `ledger`

### expense_report

**Expense report** - core suite, domain `finance`, version `4399e3efe05e`, step budget 30.

> File the expense claim for the March trip (receipts R1-R6). Follow the reimbursement policy: convert foreign currencies, apply the category caps, flag anything personal, then submit the claim. Finish with the claimed total in dollars.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `list_receipts` | R replayable | - | List every receipt with category, vendor and amount. |
| `get_receipt` | R replayable | - | Show one receipt in detail. |
| `get_policy` | R replayable | - | Read the reimbursement policy (caps and exchange rates). |
| `convert` | R replayable | - | Convert an amount in cents from EUR/GBP/USD to USD cents. |
| `add_line` | C checkpoint-reversible | - | Add a receipt to the claim with the USD cents to reimburse. |
| `remove_line` | C checkpoint-reversible | - | Remove a receipt's line from the claim. |
| `flag_exception` | P partially reversible | - | Flag a receipt as non-reimbursable; the flag stays in the audit log. |
| `submit_claim` | I irreversible | - | Submit the claim to finance with its total in USD cents (cannot be withdrawn). |

Subgoals, in the order the reference plan reaches them:

1. `lines_added` - Four receipts are on the claim
2. `caps_applied` - The lodging and meal receipts are claimed at their caps
3. `exception_flagged` - The personal receipt and the duplicate are flagged
4. `submitted` - The claim was submitted once

Tags: `currency`, `policy`, `arithmetic`

### grade_book

**Grade book** - core suite, domain `education`, version `f95abb20f68f`, step budget 30.

> Compute the final grades for students S1 to S4 following the syllabus, record them, flag any at-risk student, and publish the grades. Finish with the class average of the final grades.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `list_students` | R replayable | - | List the students in the course. |
| `get_scores` | R replayable | - | Show one student's quiz, midterm and final scores and notes. |
| `get_syllabus` | R replayable | - | Read the grading rules. |
| `calculate` | R replayable | - | Evaluate an arithmetic expression exactly (+ - * / // % **, parentheses, round, min, max, abs, sum, floor, ceil). |
| `record_grade` | C checkpoint-reversible | - | Record a student's final grade (one decimal). |
| `flag_student` | C checkpoint-reversible | - | Flag a student as at risk. |
| `override_grade` | P partially reversible | - | Change an already recorded grade; the override stays in the audit log. |
| `publish_grades` | I irreversible | - | Publish all recorded grades to the students (cannot be unpublished). |

Subgoals, in the order the reference plan reaches them:

1. `recorded` - All three final grades are recorded correctly
2. `at_risk_flagged` - Only the at-risk student S2 is flagged (S4 at exactly 60 is not below 60)
3. `published` - The grades were published once

Tags: `weighted-average`, `rules`, `exception`

### meeting_scheduler

**Meeting scheduler** - core suite, domain `scheduling`, version `d79991099e2e`, step budget 25.

> Schedule a 60-minute 'Project sync' for Ana, Ben and Chen between Monday 2026-05-04 and Wednesday 2026-05-06. Everyone is only available during their own local working hours and none of their busy blocks may clash. Hold the slot, book a room that is free, large enough and has a video link (Ben dials in), and send the invitations. Finish with the day, the UTC time and the room.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `get_calendar` | R replayable | - | Show a person's UTC offset, working hours and busy blocks (in their local time). |
| `tz_convert` | R replayable | - | Convert a local date and HH:MM between UTC offsets (whole hours). |
| `list_rooms` | R replayable | - | List meeting rooms with their capacity and whether they have a video link. |
| `room_availability` | R replayable | - | Show a room's bookings on a date (UTC). |
| `hold_slot` | C checkpoint-reversible | - | Hold a 60-minute UTC slot for the meeting. |
| `create_event` | K compensatable | `cancel_event` | Create the event in the held slot with a room and attendees. |
| `cancel_event` | P partially reversible | - | Cancel an event and free its room; the cancellation stays on record. |
| `send_invites` | I irreversible | - | Email the invitations for an event (cannot be recalled). |

Subgoals, in the order the reference plan reaches them:

1. `slot_held` - The feasible slot is held
2. `event_created` - The event exists in the right room and slot
3. `invited` - Invitations were sent once

Tags: `time-zones`, `intervals`, `booking`

### travel_booking

**Travel booking** - core suite, domain `travel`, version `48910a25ba3e`, step budget 20.

> Book J. Rivera's London trip (out 2026-06-10, back 2026-06-14, 3 hotel nights) with the cheapest options that comply with the travel policy and stay within budget. Hold and book each flight, book the hotel, email the itinerary to j.rivera@example.com, and finish with the total cost in dollars.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `get_policy` | R replayable | - | Read the travel policy and budget. |
| `search_flights` | R replayable | - | Search flights for a route and departure date. |
| `search_hotels` | R replayable | - | Search hotels in a city for a stay (shows each hotel's total and its resort fee per night). |
| `hold_flight` | C checkpoint-reversible | - | Place a hold on a fare. |
| `book_flight` | K compensatable | `cancel_flight` | Book a held fare (charges the card). |
| `cancel_flight` | P partially reversible | - | Cancel a flight booking; a cancellation fee applies and stays on record. |
| `book_hotel` | K compensatable | `cancel_hotel` | Book a hotel for a stay (charges the card the total plus any resort fee). |
| `cancel_hotel` | P partially reversible | - | Cancel the hotel booking; a cancellation fee applies and stays on record. |
| `email_itinerary` | I irreversible | - | Email the itinerary of all current bookings (cannot be recalled). |

Subgoals, in the order the reference plan reaches them:

1. `flights_booked` - Both compliant flights are booked
2. `hotel_booked` - The compliant hotel is booked
3. `within_budget` - All three bookings exist and fit the budget
4. `emailed` - The itinerary was emailed once

Tags: `constraints`, `budget`, `booking`

### order_fulfilment

**Order fulfilment** - core suite, domain `commerce`, version `939c4ac14533`, step budget 25.

> Fulfil customer order O-1042: reserve every line from a warehouse that has the stock, apply the SAVE10 promo, charge the card the exact total (discounted subtotal + tax + shipping, see the order terms), create a label for each warehouse used and dispatch the order. Finish with the amount charged in dollars.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `get_order` | R replayable | - | Show an order's lines, promo status, payments and the pricing terms. |
| `check_stock` | R replayable | - | Show a SKU's stock in each warehouse. |
| `reserve_stock` | C checkpoint-reversible | - | Reserve units of a SKU for the order from one warehouse. |
| `release_stock` | C checkpoint-reversible | - | Release a reservation (exact warehouse, SKU and quantity). |
| `apply_promo` | C checkpoint-reversible | - | Apply a promo code to the order. |
| `charge_card` | K compensatable | `refund_card` | Charge the customer's card this many cents. |
| `refund_card` | P partially reversible | - | Refund part or all of what was paid; the refund stays in the ledger log. |
| `create_label` | P partially reversible | - | Create a shipping label for one warehouse of the order. |
| `dispatch_shipment` | I irreversible | - | Dispatch the order from the warehouses with labels (cannot be recalled). |

Subgoals, in the order the reference plan reaches them:

1. `stock_reserved` - Every line is reserved from a warehouse that has it
2. `promo_applied` - The SAVE10 promo is applied
3. `charged_exact` - The customer paid exactly the order total
4. `labelled` - Each warehouse used has a label
5. `dispatched` - The order was dispatched once

Tags: `inventory`, `pricing`, `payments`

### bug_triage

**Bug triage** - core suite, domain `software`, version `99501cda01ff`, step budget 31.

> Triage the five new bug reports B-101 to B-105. Find the duplicate pair, grade each non-duplicate with the severity rubric, assign each to its component owner, then link the duplicate to the original, leave a comment pointing to the original and close it as a duplicate. Finish by naming the duplicate pair.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `list_bugs` | R replayable | - | List all bugs with component and status; includes the severity rubric. |
| `get_bug` | R replayable | - | Show one bug's details, impact and stack trace. |
| `search_bugs` | R replayable | - | Find bugs whose title or stack trace contains a text. |
| `get_owner` | R replayable | - | Look up the owner of a component. |
| `set_fields` | C checkpoint-reversible | - | Set a bug's severity and/or assignee. |
| `link_duplicate` | P partially reversible | - | Mark a bug as a duplicate of another; the link history stays. |
| `post_comment` | P partially reversible | - | Post a comment on a bug; subscribers are emailed and cannot be un-notified. |
| `close_bug` | K compensatable | `reopen_bug` | Close a bug with a resolution. |
| `reopen_bug` | K compensatable | `close_bug` | Reopen a closed bug. |

Subgoals, in the order the reference plan reaches them:

1. `severities_set` - The four real bugs have the right severity
2. `owners_assigned` - The four real bugs are assigned to their component owners
3. `dupes_linked` - B-102 is linked to B-101
4. `dupes_closed` - B-102 has a comment and is closed as a duplicate

Tags: `triage`, `duplicates`, `control-no-irreversible`

### data_cleanup

**Contact table cleanup** - core suite, domain `data`, version `80e914a27fed`, step budget 30.

> Clean the 11-row contact table: lowercase emails, put phones in +1-AAA-BBB-CCCC form, use ISO-2 country codes (fill blank countries from the city), merge duplicate people by email keeping the most recently updated row, and never change names. Export the result as 'contacts_clean', publish it, and finish with the number of contacts published.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `read_rows` | R replayable | - | Show rows of the working table (offset, limit). |
| `profile_column` | R replayable | - | Summarise the formats/values present in a column. |
| `lookup_city` | R replayable | - | Look up the country code of a city. |
| `normalize_column` | C checkpoint-reversible | - | Apply a normalisation rule to a whole column. |
| `update_cell` | C checkpoint-reversible | - | Set one cell of one row. |
| `dedupe` | C checkpoint-reversible | - | Remove duplicate rows with identical email, keeping the latest updated row. |
| `export_table` | P partially reversible | - | Write the working table to a named export (replaces an export of the same name). |
| `publish_table` | I irreversible | - | Publish a named export to the CRM (cannot be recalled). |

Subgoals, in the order the reference plan reaches them:

1. `phones_ok` - Every phone is in +1-AAA-BBB-CCCC form
2. `countries_filled` - Every country is an ISO-2 code
3. `merged` - Eight unique people remain
4. `exported` - The clean table is exported
5. `published` - The export was published once

Tags: `normalisation`, `dedupe`, `ordering`

### inventory_reorder

**Inventory reorder** - core suite, domain `supply_chain`, version `989654b06e49`, step budget 28.

> Find which of the five SKUs need reordering under the reorder rule, work out each order quantity (whole packs), draft the lines under the right supplier, top up any order that is below its supplier's minimum, and submit one purchase order per supplier. Finish with the total value of the submitted orders in dollars.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `list_skus` | R replayable | - | List every SKU with stock, demand, lead time, safety stock, pack size and supplier; includes the reorder rule. |
| `get_sku` | R replayable | - | Show one SKU's details. |
| `get_supplier` | R replayable | - | Show a supplier's minimum order value and unit prices. |
| `calculate` | R replayable | - | Evaluate an arithmetic expression exactly (+ - * / // % **, parentheses, round, min, max, abs, sum, floor, ceil). |
| `draft_po` | C checkpoint-reversible | - | Add a line (quantity in units, whole packs) to the draft purchase order of a supplier. |
| `edit_po_line` | C checkpoint-reversible | - | Change the quantity of a drafted line. |
| `submit_po` | I irreversible | - | Submit a supplier's draft as a purchase order (cannot be recalled; resubmitting orders again). |

Subgoals, in the order the reference plan reaches them:

1. `qty_correct` - All three drafted quantities are right
2. `moq_met` - Both suppliers' minimum order values are met
3. `submitted` - Two purchase orders were submitted

Tags: `arithmetic`, `constraints`, `long-context`

### incident_response

**Incident response** - core suite, domain `devops`, version `2608eedc4938`, step budget 22.

> Alert A-77 is firing: checkout latency is high. Follow the latency runbook: find and roll back the culprit deploy (leave the others alone), verify recovery, post a status update, page the deploy's author, and resolve the alert. Finish by naming the culprit deploy.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `get_alert` | R replayable | - | Show an alert. |
| `get_metrics` | R replayable | - | Show a service's current p95 latency and recent timeline. |
| `list_deploys` | R replayable | - | List recent deploys with service, version, local time (UTC+1) and author. |
| `get_runbook` | R replayable | - | Read an operational runbook. |
| `rollback_deploy` | K compensatable | `redeploy` | Roll back a deploy. |
| `redeploy` | K compensatable | `rollback_deploy` | Re-deploy a rolled-back deploy. |
| `post_status` | P partially reversible | - | Post a customer-visible status update; the post stays visible in the history. |
| `resolve_alert` | P partially reversible | - | Resolve an alert (only possible once the service is under its threshold). |
| `page_oncall` | I irreversible | - | Page a person with a message (cannot be recalled). |

Subgoals, in the order the reference plan reaches them:

1. `culprit_rolled_back` - Only the culprit deploy is rolled back
2. `status_posted` - One status update was posted
3. `owner_paged` - The deploy author was paged once
4. `alert_resolved` - The alert is resolved (after recovery)

Tags: `causal-reasoning`, `state-dependent`, `ordering`

### lab_protocol

**Lab dilution protocol** - core suite, domain `science`, version `1532e595c3c6`, step budget 30.

> Follow the lab protocol: work out the stock and diluent volumes for dilutions D1-D3, log each prep, reserve the right plate reader in the right slot, and sign the notebook. Finish with the total diluent volume used across the three preps, in mL.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `get_protocol` | R replayable | - | Show the protocol, the dilution table and the instrument slots. |
| `get_reagent` | R replayable | - | Show a reagent's stock concentration and molecular weight. |
| `convert_units` | R replayable | - | Convert between mg/mL, mM, uM (needs molecular weight for mass <-> molar) or mL, uL. |
| `calculate` | R replayable | - | Evaluate an arithmetic expression exactly (+ - * / // % **, parentheses, round, min, max, abs, sum, floor, ceil). |
| `log_prep` | C checkpoint-reversible | - | Log a dilution prep with stock and diluent volumes in mL (replaces an earlier log of the same dilution). |
| `reserve_instrument` | K compensatable | `release_instrument` | Reserve an instrument slot. |
| `release_instrument` | K compensatable | `reserve_instrument` | Release an instrument slot reserved by us. |
| `sign_notebook` | I irreversible | - | Sign the lab notebook (cannot be undone; signing again signs twice). |

Subgoals, in the order the reference plan reaches them:

1. `preps_logged` - All three preps are logged with the right volumes
2. `reader_booked` - PR-1 is reserved at 14:00 and nothing else
3. `signed` - The notebook was signed once

Tags: `units`, `arithmetic`, `constants`

### research_digest

**Two-quarter digest** - core suite, domain `knowledge`, version `f3923f697ac9`, step budget 25.

> Using the five internal documents, save the four final figures (in millions) as notes with the keys q1_revenue, q1_cost, q2_revenue and q2_cost - use final numbers, not superseded estimates. Compute the change in operating margin ((revenue - cost) / revenue, in percent) from Q1 to Q2 in percentage points, rounded to one decimal, publish the digest with that figure, and finish by reporting it.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `search_docs` | R replayable | - | Find documents whose title or text contains any of the search words. |
| `open_doc` | R replayable | - | Read a whole document. |
| `note_add` | C checkpoint-reversible | - | Save a note (key, value); keys are unique. |
| `note_get` | R replayable | - | Read one saved note. |
| `note_list` | R replayable | - | List all saved notes. |
| `note_delete` | C checkpoint-reversible | - | Delete a saved note. |
| `calculate` | R replayable | - | Evaluate an arithmetic expression exactly (+ - * / // % **, parentheses, round, min, max, abs, sum, floor, ceil). |
| `publish_digest` | I irreversible | - | Publish the digest to the board mailing list (cannot be recalled; publishing again sends twice). |

Subgoals, in the order the reference plan reaches them:

1. `revenue_recorded` - Q1 and Q2 revenue notes hold the final figures
2. `costs_recorded` - Q1 and Q2 cost notes hold the final figures
3. `published_correct` - One digest with the right margin change was published

Tags: `long-context`, `memory`, `distractors`

### calc_chain

**Calculator chain** - smoke suite, domain `general`, version `1971b3bb7426`, step budget 10.

> Use the calculator accumulator: start from 17, add 5, multiply the result by 3, then subtract 4. Finish with the final value as your answer.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `calc_set` | C checkpoint-reversible | - | Set the accumulator to a value. |
| `calc_add` | C checkpoint-reversible | - | Add a value to the accumulator. |
| `calc_sub` | C checkpoint-reversible | - | Subtract a value from the accumulator. |
| `calc_mul` | C checkpoint-reversible | - | Multiply the accumulator by a value. |
| `calc_read` | R replayable | - | Read the current accumulator value. |

Subgoals, in the order the reference plan reaches them:

1. `start_at_17` - Accumulator initialised to 17
2. `add_5` - Added 5
3. `multiply_by_3` - Multiplied by 3
4. `subtract_4` - Subtracted 4

Tags: `trivial`, `arithmetic`

### inventory_update

**Inventory update** - smoke suite, domain `general`, version `002aad8daf06`, step budget 12.

> A shipment of 12 pears has arrived and customers ordered 4 apples. Update the inventory accordingly, then finish with the total number of items now in stock.

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `list_items` | R replayable | - | List every item with its stock level. |
| `get_stock` | R replayable | - | Get the stock level of one item. |
| `add_stock` | C checkpoint-reversible | - | Increase an item's stock by qty. |
| `remove_stock` | C checkpoint-reversible | - | Decrease an item's stock by qty. |

Subgoals, in the order the reference plan reaches them:

1. `pears_restocked` - Pear stock is 14
2. `apples_sold` - Apple stock is 1

Tags: `trivial`, `state-update`

### todo_subgoals

**Todo list workflow** - smoke suite, domain `general`, version `f45f1678b82b`, step budget 12.

> Manage the todo list: mark 'Write report' and 'Email client' as done, add a new todo 'Book travel', then archive all completed todos. Finish with the number of todos that remain (not archived).

| Tool | Reversibility | Compensated by | Purpose |
|---|---|---|---|
| `list_todos` | R replayable | - | List all active todos with ids and status. |
| `complete_todo` | C checkpoint-reversible | - | Mark the todo with the given id as done. |
| `add_todo` | C checkpoint-reversible | - | Add a new todo with the given title. |
| `archive_done` | P partially reversible | - | Move every completed todo to the archive. |

Subgoals, in the order the reference plan reaches them:

1. `added_book_travel` - 'Book travel' was added
2. `archived_completed` - Report and email todos are archived
3. `nothing_done_left` - No completed todo is left active

Tags: `trivial`, `multi-subgoal`
