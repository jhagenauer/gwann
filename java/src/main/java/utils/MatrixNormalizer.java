package utils;

import org.apache.commons.math3.stat.descriptive.SummaryStatistics;
import org.jblas.DoubleMatrix;

public class MatrixNormalizer extends Normalizer {
	
	public MatrixNormalizer( Transformation[] transf, DoubleMatrix X, boolean lastIc ) {
		this.transf = transf;
				
		this.ds = new SummaryStatistics[transf.length][X.columns - (lastIc ? 1 : 0)];
		this.idx = new int[transf.length][];
		for( int i = 0; i < transf.length; i++ ) {
			Transformation t = transf[i];
			if( t.idx != null )
				this.idx[i] = t.idx;
			else {
				this.idx[i] = new int[X.columns - (lastIc ? 1 : 0)];
				for( int j = 0; j < this.idx[i].length; j++ )
					this.idx[i][j] = j;
			}
			
			// calculate summary statistics before applying t
			ds[i] = new SummaryStatistics[idx[i].length];
			for( int j = 0; j < idx[i].length; j++ ) {
				ds[i][j] = new SummaryStatistics();
				for( int k = 0; k < X.rows; k++  )
					ds[i][j].addValue(X.get(k,idx[i][j]));			
			}
						
			// normalize, affects subsequent summary statistics
			for( int j = 0; j < idx[i].length; j++ )
				for (int k = 0; k < X.rows; k++ ) 
					X.put(k,idx[i][j],t.normalize(X.get(k,idx[i][j]), ds[i][j], false));				
		}
	}
	
	public void normalize(DoubleMatrix X) {	
		for( int i = 0; i < transf.length; i++ ) {
			Transformation t = transf[i];
			
			for( int j = 0; j < idx[i].length; j++ )
				for (int k = 0; k < X.rows; k++ )
					X.put(k,idx[i][j],t.normalize(X.get(k,idx[i][j]), ds[i][j], false));			
		}
	}
	
	public void denormalize(DoubleMatrix X) {
		for( int i = transf.length-1; i >= 0 ; i-- ) {
			Transformation t = transf[i];
			
			for( int j = 0; j < idx[i].length; j++ )
				for (int k = 0; k < X.rows; k++ )
					X.put(k,idx[i][j],t.normalize(X.get(k,idx[i][j]), ds[i][j], true));			
		}
	}
}
