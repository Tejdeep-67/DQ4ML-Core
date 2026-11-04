import scipy.stats as stats
import numpy as np

def compare_models(y_test, y_pred1, y_pred2, name1="Model 1", name2="Model 2"):
    """
    Compares two model predictions on the same test set using McNemar's test.
    Returns a structured JSON-serializable dict.
    """
    try:
        y_test = np.array(y_test)
        y_pred1 = np.array(y_pred1)
        y_pred2 = np.array(y_pred2)
        
        correct1 = (y_test == y_pred1)
        correct2 = (y_test == y_pred2)
        
        b = np.sum(correct1 & ~correct2)
        c = np.sum(~correct1 & correct2)
        
        # McNemar's test with continuity correction
        if b + c == 0:
            chi2 = 0.0
            p_value = 1.0
        else:
            chi2 = (abs(b - c) - 1.0)**2 / (b + c)
            p_value = 1.0 - stats.chi2.cdf(chi2, 1)
            
        significant = p_value < 0.05
        
        return {
            "metric_compared": "Accuracy (Correct Predictions)",
            "conditions_compared": f"{name1} vs {name2}",
            "test_used": "McNemar's Test",
            "test_statistic": float(chi2),
            "p_value": float(p_value),
            "significant": bool(significant),
            "effect_size": f"+{b} / -{c}",
            "effect_size_info": f"{name1} was correct when {name2} was wrong in {b} cases. {name2} was correct when {name1} was wrong in {c} cases.",
            "status": "SUCCESS"
        }
    except Exception as e:
        return {
            "status": "FAILED",
            "error_message": str(e)
        }
