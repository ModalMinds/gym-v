#!/bin/bash
# Watch eval progress and regenerate HTML report every 3 minutes
RESULTS_JSON="reports/difficulty_eval_3level/results.json"
OUTPUT_DIR="reports/difficulty_eval_3level"
LAST_SIZE=0

cd /Users/geniusgu/Code/projects/gym-unified/gym-v

while true; do
    if [ -f "$RESULTS_JSON" ]; then
        CURRENT_SIZE=$(stat -f%z "$RESULTS_JSON" 2>/dev/null || echo 0)
        if [ "$CURRENT_SIZE" != "$LAST_SIZE" ]; then
            echo "$(date '+%H:%M:%S') Results updated (${CURRENT_SIZE} bytes), regenerating report..."
            .venv/bin/python scripts/generate_difficulty_report.py \
                --input "$RESULTS_JSON" \
                --output-dir "$OUTPUT_DIR" 2>&1 | tail -5
            LAST_SIZE=$CURRENT_SIZE
            echo "$(date '+%H:%M:%S') Report ready at $OUTPUT_DIR/index.html"
            echo "---"
        fi
    fi
    sleep 180  # Check every 3 minutes
done
