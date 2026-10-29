.PHONY: help install run run-side run-front run-diagonal clean

# Default target
.DEFAULT_GOAL := help

# Colors for output
BLUE := \033[0;34m
GREEN := \033[0;32m
YELLOW := \033[0;33m
NC := \033[0m # No Color

help:
	@echo "$(BLUE)================================$(NC)"
	@echo "$(BLUE)Gym Form Analysis Pipeline$(NC)"
	@echo "$(BLUE)================================$(NC)"
	@echo ""
	@echo "$(GREEN)Usage:$(NC)"
	@echo "  make run VIDEO=squat.mp4 VIEW=side"
	@echo "  make run-side VIDEO=squat.mp4"
	@echo "  make run-front VIDEO=pushup.mp4"
	@echo "  make run-diagonal VIDEO=bench.mp4"
	@echo ""
	@echo "$(GREEN)Targets:$(NC)"
	@echo "  $(YELLOW)run$(NC)            Run pipeline with video and view"
	@echo "                 Required: VIDEO=filename.mp4 VIEW=side|front|diagonal"
	@echo "  $(YELLOW)run-side$(NC)       Run with side view (default)"
	@echo "  $(YELLOW)run-front$(NC)      Run with front view"
	@echo "  $(YELLOW)run-diagonal$(NC)   Run with diagonal view"
	@echo "  $(YELLOW)install$(NC)        Install dependencies"
	@echo "  $(YELLOW)clean$(NC)          Remove cache files and outputs"
	@echo ""
	@echo "$(GREEN)Examples:$(NC)"
	@echo "  make run VIDEO=squat_1human.mp4 VIEW=side"
	@echo "  make run-side VIDEO=pushup_side.mp4"
	@echo "  make run-front VIDEO=benchpress.mp4"
	@echo ""

install:
	@echo "$(BLUE)Installing dependencies...$(NC)"
	pip install -q ultralytics opencv-python scikit-learn scipy pandas numpy joblib tqdm
	@echo "$(GREEN)✓ Dependencies installed$(NC)"

# Main run target - requires VIDEO and VIEW
run:
	@if [ -z "$(VIDEO)" ] || [ -z "$(VIEW)" ]; then \
		echo "$(YELLOW)Error: Missing required parameters$(NC)"; \
		echo "Usage: make run VIDEO=filename.mp4 VIEW=side|front|diagonal"; \
		exit 1; \
	fi
	@if [ ! -f "$(VIDEO)" ]; then \
		echo "$(YELLOW)Error: Video file not found: $(VIDEO)$(NC)"; \
		exit 1; \
	fi
	@echo "$(BLUE)================================$(NC)"
	@echo "$(BLUE)Starting Analysis Pipeline$(NC)"
	@echo "$(BLUE)================================$(NC)"
	@echo "Video: $(VIDEO)"
	@echo "View:  $(VIEW)"
	@echo ""
	python main.py "$(VIDEO)" --view "$(VIEW)"

# Convenience targets with pre-set views
run-side:
	@if [ -z "$(VIDEO)" ]; then \
		echo "$(YELLOW)Error: Missing VIDEO parameter$(NC)"; \
		echo "Usage: make run-side VIDEO=filename.mp4"; \
		exit 1; \
	fi
	@$(MAKE) run VIDEO="$(VIDEO)" VIEW="side"

run-front:
	@if [ -z "$(VIDEO)" ]; then \
		echo "$(YELLOW)Error: Missing VIDEO parameter$(NC)"; \
		echo "Usage: make run-front VIDEO=filename.mp4"; \
		exit 1; \
	fi
	@$(MAKE) run VIDEO="$(VIDEO)" VIEW="front"

run-diagonal:
	@if [ -z "$(VIDEO)" ]; then \
		echo "$(YELLOW)Error: Missing VIDEO parameter$(NC)"; \
		echo "Usage: make run-diagonal VIDEO=filename.mp4"; \
		exit 1; \
	fi
	@$(MAKE) run VIDEO="$(VIDEO)" VIEW="diagonal"

# Clean up cache and outputs
clean:
	@echo "$(YELLOW)Cleaning cache and output files...$(NC)"
	@find . -name "*.kp_*.npz" -delete
	@find . -name "*_coach.mp4" -delete
	@find . -name "*_coach.json" -delete
	@echo "$(GREEN)✓ Cleaned$(NC)"

.PHONY: help install run run-side run-front run-diagonal clean
