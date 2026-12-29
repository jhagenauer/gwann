package utils;

import org.apache.commons.math3.stat.descriptive.SummaryStatistics;

public abstract class Normalizer {
	Transformation[] transf;
	SummaryStatistics[][] ds;
	int[][] idx;
}
